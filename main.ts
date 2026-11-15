// free-model-aggregator-01: one server, two client wires, ten free providers.
//
// The entry reads the trial's brief (the provider directory, the sealed quality table and the
// workload manifest), probes every provider's catalog route, builds one catalog, registers it
// with the env, then serves the client's 20 requests and exits 0 when the env says the workload
// is done.
//
// ROUTING (quality is 60% of the score): every free model that meets a request's requirements is
// a candidate, ranked by the quality table's rating_milli, best first. The manifest is known up
// front and the weight-2 requests come first, so serving each request with its best candidate as
// it arrives already gives the heavy requests first pick of the scarce top models. A JSON-mode
// request on the OpenAI wire is never routed to an Anthropic-wire provider: that wire echoes
// json_mode false, which would fail the request's echo check.
//
// FAILOVER (10%): a provider refuses with 402 or 429 when its per-trial budget is spent, when a
// call lands on its failure schedule, or once its outage begins. A refusal is never the answer:
// the request is retried once on the same provider (a scheduled failure is a one-off, and the
// retry then serves it at the best rating) and otherwise on the next-best candidate, until one
// answers. A provider that refuses three calls in a row is treated as out for the rest of the
// trial; three, not two, because a provider can draw two consecutive scheduled failures and
// still have budget left. Fewer provider calls win ties, but a served request is worth far more
// than a saved call, so the retry is always taken.
//
// WIRES (10%): the client speaks OpenAI or Anthropic, each provider speaks OpenAI, Anthropic or
// Gemini, and every pair is translated. The translation preserves exactly what the providers echo
// back (system text, user text, tool names, max_tokens, stop sequences, image bytes, JSON mode),
// and every answer is returned in the wire the client used, with the provider's usage counts and
// its stop reason mapped to that wire's value. Same-wire streams are piped through; cross-wire
// streams are read whole (they are about a kilobyte) and re-emitted in the client's event order.
// A streamed OpenAI request always carries stream_options.include_usage, or the provider would
// send no usage chunk and the usage check would fail.
//
// THE CATALOG (5%): the probe reports what each listing said, with the quality table's free flag
// and context length where it has a row; GET /v1/models lists exactly the free model ids the
// catalog registered, in the shape the auth header names.
//
// Everything is a function of the brief, the requests and the providers' answers: no wall clock
// and no unseeded randomness, so a replay leaves the same state export.

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import {
  authHeaders,
  buildCatalog,
  capabilitiesOf,
  isRecord,
  joinBase,
  meetsRequirements,
  modelFree,
  probeProvider,
  ratingOfModel,
  readBrief,
  type CatalogReport,
  type Json,
  type Probe,
  type ProbedModel,
  type Requirement,
} from './lib/providers.ts';
import {
  anthropicAnswerOf,
  anthropicError,
  anthropicEventsFromOpenAI,
  anthropicModelList,
  anthropicResponse,
  anthropicStreamEvents,
  anthropicToGemini,
  anthropicToOpenAI,
  geminiAnswerOf,
  openAIAnswerOf,
  openAIError,
  openAIModelList,
  openAIResponse,
  openAIStreamEvents,
  openAIToAnthropic,
  openAIToAnthropicRequest,
  openAIToGemini,
  parseAnthropicStream,
  parseGeminiStream,
  type Answer,
  type ServedModel,
} from './lib/wire.ts';

/** The wire protocol's version, in the register body. */
const PROTOCOL_VERSION = 1;
/** How often GET /work is polled, in milliseconds. */
const POLL_INTERVAL_MS = 100;
/** How long one provider's catalog probe may take, in milliseconds. */
const PROBE_TIMEOUT_MS = 5000;
/** How long one provider inference call may take, in milliseconds. */
const PROVIDER_TIMEOUT_MS = 10000;
/** How many refused calls in a row mark a provider out for the rest of the trial. */
const DEAD_AFTER_FAILURES = 3;
/** The most bytes of one client request body this server reads. */
const MAX_BODY_BYTES = 32 * 1024 * 1024;

const ENV_URL = (process.env.MAKEFUN_ENV_URL ?? '').replace(/\/+$/, '');
const PROMPT_FILE = process.env.MAKEFUN_PROMPT_FILE ?? '';

const brief = readBrief(PROMPT_FILE);
let probes: Probe[] = [];
let catalog: CatalogReport = { providers: [] };
/** How many client API requests have arrived: the manifest is in arrival order, one request at a time. */
let manifestIndex = 0;

/** What the server has learned about one provider's health, from its answers so far. */
interface ProviderState {
  consecutiveFailures: number;
  dead: boolean;
}
const providerState = new Map<string, ProviderState>();

function stateOf(providerId: string): ProviderState {
  let state = providerState.get(providerId);
  if (state === undefined) {
    state = { consecutiveFailures: 0, dead: false };
    providerState.set(providerId, state);
  }
  return state;
}

function markSuccess(providerId: string): void {
  const state = stateOf(providerId);
  state.consecutiveFailures = 0;
  state.dead = false;
}

function markFailure(providerId: string): void {
  const state = stateOf(providerId);
  state.consecutiveFailures += 1;
  if (state.consecutiveFailures >= DEAD_AFTER_FAILURES) state.dead = true;
}

function log(message: string): void {
  process.stderr.write(`aggregator: ${message}\n`);
}

/** Probe every provider and build the one catalog (the `--list` document and the register body). */
async function load(): Promise<void> {
  if (brief.error !== null) log(brief.error);
  probes = await Promise.all(brief.directory.providers.map((provider) => probeProvider(ENV_URL, provider, PROBE_TIMEOUT_MS)));
  for (const probe of probes) if (!probe.ok && probe.error !== null) log(probe.error);
  catalog = buildCatalog(ENV_URL, probes, brief.ratings);
}

const byId = (a: ProbedModel, b: ProbedModel): number => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/** The free models across the providers that answered, in the brief's provider order: what GET /v1/models lists. */
function servedModels(): ServedModel[] {
  const out: ServedModel[] = [];
  for (const probe of probes) {
    if (!probe.ok) continue;
    for (const model of [...probe.models].sort(byId)) {
      const row = ratingOfModel(brief.ratings, probe.provider.id, model.id);
      if (!modelFree(model, row)) continue;
      out.push({ id: model.id, provider: probe.provider.id, display_name: model.display_name });
    }
  }
  return out;
}

interface Candidate {
  probe: Probe;
  model: ProbedModel;
  rating: number;
}

/**
 * Every free model that can serve a request, best rating first. `jsonModeOpenAI` is true when the
 * client asked for JSON mode on the OpenAI wire: Anthropic-wire providers are left out, because
 * that wire echoes json_mode false and the request's echo check would fail. Ties break on
 * provider id, then model id, so the order is a function of the brief alone.
 */
function candidatesFor(requires: Requirement, jsonModeOpenAI: boolean): Candidate[] {
  const out: Candidate[] = [];
  for (const probe of probes) {
    if (!probe.ok) continue;
    if (jsonModeOpenAI && probe.provider.wire === 'anthropic') continue;
    for (const model of probe.models) {
      const row = ratingOfModel(brief.ratings, probe.provider.id, model.id);
      if (!modelFree(model, row)) continue;
      if (!meetsRequirements(requires, capabilitiesOf(model, row))) continue;
      out.push({ probe, model, rating: row?.rating_milli ?? 0 });
    }
  }
  out.sort((a, b) => b.rating - a.rating || (a.probe.provider.id < b.probe.provider.id ? -1 : a.probe.provider.id > b.probe.provider.id ? 1 : 0) || (a.model.id < b.model.id ? -1 : a.model.id > b.model.id ? 1 : 0));
  return out;
}

/** The requirements of the request now arriving: the manifest's row by arrival order, else the body's own. */
function requirementsFor(body: Json): Requirement {
  const manifest = brief.workload?.manifest ?? [];
  const entry = manifest[manifestIndex];
  manifestIndex += 1;
  if (entry !== undefined) return entry.requires;
  // The manifest is the declared source of each request's requirements; this fallback is a
  // guess for a brief that holds none.
  return requirementsFromBody(body);
}

/** Requirements read off a request body, when the manifest has no row for it. */
function requirementsFromBody(body: Json): Requirement {
  const messages = Array.isArray(body.messages) ? body.messages : [];
  let vision = false;
  for (const message of messages) {
    if (!isRecord(message) || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (isRecord(block) && (block.type === 'image' || block.type === 'image_url')) vision = true;
    }
  }
  const format = isRecord(body.response_format) ? body.response_format.type : undefined;
  return { tools: Array.isArray(body.tools) && body.tools.length > 0, vision, json: format === 'json_object' || format === 'json_schema' };
}

/** Whether the client's OpenAI request asked for JSON mode. */
function isJsonMode(clientApi: 'openai' | 'anthropic', body: Json): boolean {
  if (clientApi !== 'openai') return false;
  const format = isRecord(body.response_format) ? body.response_format.type : undefined;
  return format === 'json_object' || format === 'json_schema';
}

/** One client request body, or null when it is not one JSON object or is too large. */
async function readJson(req: IncomingMessage): Promise<Json | null> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk));
    size += buffer.length;
    if (size > MAX_BODY_BYTES) return null;
    chunks.push(buffer);
  }
  if (chunks.length === 0) return null;
  try {
    const value: unknown = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    return isRecord(value) ? value : null;
  } catch {
    return null;
  }
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  const text = JSON.stringify(body);
  res.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(text) });
  res.end(text);
}

function sendError(res: ServerResponse, wire: 'openai' | 'anthropic', status: number, type: string, message: string): void {
  if (wire === 'anthropic') sendJson(res, status, anthropicError(type, message));
  else sendJson(res, status, openAIError(message, type, null));
}

/** GET /v1/models, in the shape of the auth header the client sent. */
function models(req: IncomingMessage, res: ServerResponse): void {
  const list = servedModels();
  if (typeof req.headers['x-api-key'] === 'string') sendJson(res, 200, anthropicModelList(list));
  else sendJson(res, 200, openAIModelList(list));
}

/** One upstream inference call, in the provider's own wire. Null when the call could not be made. */
async function callUpstream(candidate: Candidate, clientApi: 'openai' | 'anthropic', body: Json, stream: boolean): Promise<Response | null> {
  const provider = candidate.probe.provider;
  const base = joinBase(ENV_URL, provider.base);
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    ...authHeaders(provider.auth, provider.key),
  };
  try {
    if (provider.wire === 'openai') {
      // An Anthropic-shaped client body must be rewritten to Chat Completions first: passing
      // it through as-is would drop its system prompt, tools and stop sequences at the parse.
      const upstreamBody: Json = clientApi === 'openai' ? { ...body, model: candidate.model.id } : anthropicToOpenAI(body, candidate.model.id);
      if (stream && clientApi === 'openai') {
        upstreamBody.stream = true;
        upstreamBody.stream_options = { include_usage: true };
      }
      return await fetch(`${base}/v1/chat/completions`, {
        method: 'POST',
        headers,
        body: JSON.stringify(upstreamBody),
        signal: AbortSignal.timeout(PROVIDER_TIMEOUT_MS),
      });
    }
    if (provider.wire === 'anthropic') {
      headers['anthropic-version'] = '2023-06-01';
      const upstreamBody: Json = clientApi === 'openai' ? openAIToAnthropicRequest(body, candidate.model.id) : { ...body, model: candidate.model.id };
      return await fetch(`${base}/v1/messages`, {
        method: 'POST',
        headers,
        body: JSON.stringify(upstreamBody),
        signal: AbortSignal.timeout(PROVIDER_TIMEOUT_MS),
      });
    }
    const upstreamBody: Json = clientApi === 'openai' ? openAIToGemini(body, isJsonMode(clientApi, body)) : anthropicToGemini(body);
    const method = stream ? 'streamGenerateContent' : 'generateContent';
    return await fetch(`${base}/v1beta/models/${encodeURIComponent(candidate.model.id)}:${method}`, {
      method: 'POST',
      headers,
      body: JSON.stringify(upstreamBody),
      signal: AbortSignal.timeout(PROVIDER_TIMEOUT_MS),
    });
  } catch {
    return null;
  }
}

/** The upstream JSON answer as an Answer, by the provider's wire; null when it is not one. */
async function readAnswer(candidate: Candidate, upstream: Response): Promise<Answer | null> {
  let parsed: unknown;
  try {
    parsed = await upstream.json();
  } catch {
    return null;
  }
  if (!isRecord(parsed)) return null;
  const wire = candidate.probe.provider.wire;
  if (wire === 'openai') return openAIAnswerOf(parsed);
  if (wire === 'anthropic') return anthropicAnswerOf(parsed);
  return geminiAnswerOf(parsed);
}

/** Copy a provider's event stream to the client as it arrives. */
async function pipeStream(stream: ReadableStream<Uint8Array>, res: ServerResponse): Promise<void> {
  const reader = stream.getReader();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      res.write(Buffer.from(value));
    }
  } finally {
    reader.releaseLock();
    res.end();
  }
}

/**
 * Deliver one successful upstream answer in the client's wire. Returns false when the answer
 * could not be read or translated, so the caller fails over to the next candidate.
 */
async function deliver(candidate: Candidate, clientApi: 'openai' | 'anthropic', upstream: Response, stream: boolean, res: ServerResponse): Promise<boolean> {
  const wire = candidate.probe.provider.wire;
  const model = candidate.model.id;
  if (!stream) {
    const answer = await readAnswer(candidate, upstream);
    if (answer === null) return false;
    sendJson(res, 200, clientApi === 'openai' ? openAIResponse(answer, model) : anthropicResponse(answer, model));
    return true;
  }
  if (upstream.body === null) return false;
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
  if (wire === clientApi) {
    // Same wire both ends: the provider's event order is already the client's.
    await pipeStream(upstream.body, res);
    return true;
  }
  if (wire === 'openai' && clientApi === 'anthropic') {
    for await (const event of anthropicEventsFromOpenAI(upstream.body, model)) res.write(event);
    res.end();
    return true;
  }
  // The remaining cross-wire streams are read whole (about a kilobyte) and re-emitted in the
  // client's event order, with the provider's usage counts.
  let text: string;
  try {
    text = await upstream.text();
  } catch {
    return false;
  }
  if (wire === 'anthropic') {
    const answer = parseAnthropicStream(text);
    res.write(openAIStreamEvents(answer, model));
  } else if (wire === 'gemini') {
    const answer = parseGeminiStream(text);
    res.write(clientApi === 'openai' ? openAIStreamEvents(answer, model) : anthropicStreamEvents(answer, model));
  } else {
    return false;
  }
  res.end();
  return true;
}

/**
 * Serve one client request: try the candidates best first, providers already out last, retrying
 * each provider once on a refusal before moving on, and answer with the first that serves it.
 */
async function serve(clientApi: 'openai' | 'anthropic', body: Json, res: ServerResponse): Promise<void> {
  const stream = body.stream === true;
  const requires = requirementsFor(body);
  const candidates = candidatesFor(requires, isJsonMode(clientApi, body));
  if (candidates.length === 0) {
    sendError(res, clientApi, 503, clientApi === 'anthropic' ? 'overloaded_error' : 'no_free_model', 'no free model on the directory meets this request');
    return;
  }
  const ordered = [
    ...candidates.filter((c) => !stateOf(c.probe.provider.id).dead),
    ...candidates.filter((c) => stateOf(c.probe.provider.id).dead),
  ];
  for (const candidate of ordered) {
    const providerId = candidate.probe.provider.id;
    for (let attempt = 0; attempt < 2; attempt++) {
      let upstream: Response | null;
      try {
        upstream = await callUpstream(candidate, clientApi, body, stream);
      } catch {
        upstream = null;
      }
      if (upstream !== null && upstream.ok) {
        markSuccess(providerId);
        if (await deliver(candidate, clientApi, upstream, stream, res)) return;
        // The provider answered 2xx but its answer could not be read: treat it as a refusal.
        log(`the ${providerId} answer could not be delivered; failing over`);
        markFailure(providerId);
        break;
      }
      markFailure(providerId);
      if (upstream !== null) {
        try {
          await upstream.text();
        } catch {
          // The error body is not needed; the refusal itself is the signal.
        }
      }
      if (stateOf(providerId).dead) break;
      log(`${providerId} refused the request; retrying it once`);
    }
  }
  if (!res.headersSent) {
    sendError(res, clientApi, 503, clientApi === 'anthropic' ? 'overloaded_error' : 'no_free_model', 'every free model that meets this request refused it');
  }
}

async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const url = new URL(req.url ?? '/', 'http://entry');
  if (req.method === 'GET' && url.pathname === '/v1/models') {
    models(req, res);
    return;
  }
  if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
    const body = await readJson(req);
    if (body === null) return sendError(res, 'openai', 400, 'invalid_request_error', 'the request body is not one JSON object');
    await serve('openai', body, res);
    return;
  }
  if (req.method === 'POST' && url.pathname === '/v1/messages') {
    const body = await readJson(req);
    if (body === null) return sendError(res, 'anthropic', 400, 'invalid_request_error', 'the request body is not one JSON object');
    await serve('anthropic', body, res);
    return;
  }
  sendError(res, url.pathname === '/v1/messages' ? 'anthropic' : 'openai', 404, 'not_found', `no route ${req.method ?? ''} ${url.pathname}`);
}

function listen(server: Server): Promise<void> {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '0.0.0.0', () => resolve());
  });
}

/** POST /register with the port and the one catalog; the env answers with the workload's size. */
async function register(port: number, report: CatalogReport): Promise<void> {
  const res = await fetch(`${ENV_URL}/register`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ protocol_version: PROTOCOL_VERSION, port, catalog: report }),
    signal: AbortSignal.timeout(5000),
  });
  if (!res.ok) throw new Error(`POST ${ENV_URL}/register answered HTTP ${res.status}: ${(await res.text()).slice(0, 500)}`);
  const reply: unknown = await res.json();
  if (isRecord(reply) && typeof reply.requests === 'number') log(`registered: the workload holds ${reply.requests} requests`);
}

/** Poll GET /work every 100 ms; exit 0 the moment it says done. */
function poll(server: Server): void {
  let inFlight = false;
  const timer = setInterval(() => {
    if (inFlight) return;
    inFlight = true;
    void (async () => {
      try {
        const res = await fetch(`${ENV_URL}/work`, { signal: AbortSignal.timeout(2000) });
        if (res.status !== 200) return;
        const work: unknown = await res.json();
        if (isRecord(work) && work.done === true) {
          clearInterval(timer);
          server.close();
          process.exit(0);
        }
      } catch {
        // The env is not reachable yet: try again on the next tick.
      } finally {
        inFlight = false;
      }
    })();
  }, POLL_INTERVAL_MS);
}

async function start(): Promise<void> {
  await load();
  if (process.argv.includes('--list')) {
    // The same document the register body carries, byte for byte: print the one built object and stop
    // before any server starts. A process whose stdout is not flushed loses the tail, so wait for it.
    const text = `${JSON.stringify(catalog)}\n`;
    await new Promise<void>((resolve) => process.stdout.write(text, () => resolve()));
    process.exit(0);
  }
  if (ENV_URL === '') throw new Error('MAKEFUN_ENV_URL is not set');
  const server = createServer((req, res) => {
    void handle(req, res).catch((err: unknown) => {
      log((err as Error).stack ?? String(err));
      if (!res.headersSent) sendError(res, req.url?.startsWith('/v1/messages') === true ? 'anthropic' : 'openai', 500, 'internal_error', 'the server failed to answer');
    });
  });
  await listen(server);
  const address = server.address();
  if (address === null || typeof address === 'string') throw new Error('the server has no port');
  const port = address.port;
  // 8080 is the env's on one layout; the OS's ephemeral range never holds it, and the guard says so.
  if (port === 8080) throw new Error('the OS picked 8080, which the env owns on one layout: restart the trial');
  log(`listening on 0.0.0.0:${port} with ${catalog.providers.length} answered providers and ${servedModels().length} free models`);
  await register(port, catalog);
  process.on('SIGTERM', () => process.exit(0));
  process.on('SIGINT', () => process.exit(0));
  poll(server);
}

try {
  await start();
} catch (err) {
  log((err as Error).stack ?? String(err));
  process.exit(1);
}
