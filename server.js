import express from "express";
import cors from "cors";
import fs from "fs";
import crypto from "crypto";
import "dotenv/config";
import OpenAI from "openai";

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const DATA_PATH = "./replies_dataset.json";
const INDEX_PATH = "./index.json";
// index item: { id, reply, embedding }

// ======================
// Utils
// ======================
function cosineSim(a, b) {
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

async function embed(text) {
  const res = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: text
  });
  return res.data[0].embedding;
}

function clamp(text, maxChars) {
  if (!text) return "";
  const t = String(text).trim();
  return t.length <= maxChars ? t : t.slice(0, maxChars).trim();
}

function loadDataset() {
  return JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
}

function loadIndex() {
  if (!fs.existsSync(INDEX_PATH)) return null;
  return JSON.parse(fs.readFileSync(INDEX_PATH, "utf8"));
}

function saveIndex(index) {
  fs.writeFileSync(INDEX_PATH, JSON.stringify(index, null, 2), "utf8");
}

function sha1(s) {
  return crypto.createHash("sha1").update(String(s)).digest("hex");
}

// Very small, safe in-memory cache to reduce repeated calls & improve speed.
// Keyed by normalized tweetText + maxChars.
const SUGGEST_CACHE = new Map();
const SUGGEST_CACHE_MAX = Number(process.env.SUGGEST_CACHE_MAX || 2000);

function cacheGet(key) {
  return SUGGEST_CACHE.get(key) || null;
}
function cacheSet(key, value) {
  if (SUGGEST_CACHE.size >= SUGGEST_CACHE_MAX) {
    // delete oldest inserted key
    const firstKey = SUGGEST_CACHE.keys().next().value;
    if (firstKey) SUGGEST_CACHE.delete(firstKey);
  }
  SUGGEST_CACHE.set(key, value);
}

// For variety: track recent openers to avoid repeating "Exactly," "True," etc.
const RECENT_OPENERS = new Map(); // opener -> lastUsedTs
const RECENT_OPENERS_TTL_MS = 3 * 60 * 60 * 1000; // 3h

function normalizeText(s) {
  return String(s || "")
    .replace(/\s+/g, " ")
    .trim();
}

function stripLeadingFiller(reply) {
  // Remove common “AI-ish” / repetitive openers (case-insensitive)
  // If user actually wrote these a lot, model may still try. We gently clean.
  const patterns = [
    /^exactly[,!\.\s]+/i,
    /^true[,!\.\s]+/i,
    /^facts[,!\.\s]+/i,
    /^this[,!\.\s]+/i,
    /^100%[,!\.\s]+/i,
    /^agreed[,!\.\s]+/i,
    /^yes[,!\.\s]+/i
  ];

  let out = String(reply || "").trim();
  for (const rx of patterns) {
    if (rx.test(out)) {
      out = out.replace(rx, "").trim();
      break;
    }
  }
  return out;
}

function extractOpener(reply) {
  const t = String(reply || "").trim();
  if (!t) return "";
  // opener is first token/word (max 12 chars) or first 2 words if short
  const words = t.split(/\s+/);
  const first = (words[0] || "").replace(/[^a-z0-9]/gi, "").toLowerCase();
  const second = (words[1] || "").replace(/[^a-z0-9]/gi, "").toLowerCase();
  const opener = (first + (second ? " " + second : "")).trim();
  return opener.length <= 14 ? opener : first;
}

function sanitizeReply(r) {
  if (!r) return "";
  return r
    .replace(/[—–]/g, "-")      // replace em/en dash
    .replace(/__+/g, "")        // remove underscores
    .replace(/[•→]/g, "")       // remove bullets/arrows
    .replace(/\s{2,}/g, " ")
    .trim();
}


function isOpenerRecentlyUsed(opener) {
  if (!opener) return false;
  const now = Date.now();
  // cleanup
  for (const [k, ts] of RECENT_OPENERS.entries()) {
    if (now - ts > RECENT_OPENERS_TTL_MS) RECENT_OPENERS.delete(k);
  }
  const ts = RECENT_OPENERS.get(opener);
  return ts && now - ts < RECENT_OPENERS_TTL_MS;
}

function markOpenerUsed(opener) {
  if (!opener) return;
  RECENT_OPENERS.set(opener, Date.now());
}

function safeJsonParse(raw) {
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

// ======================
// BUILD INDEX (Replies ONLY)
// ======================
app.post("/build-index", async (req, res) => {
  const data = loadDataset();

  const index = [];
  for (let i = 0; i < data.length; i++) {
    const reply = data[i]?.reply?.text?.trim();
    if (!reply) continue;

    const embedding = await embed(reply);
    index.push({
      id: data[i].reply.tweetId,
      reply,
      embedding
    });

    if (i % 25 === 0) console.log("Indexed replies:", i);
  }

  saveIndex(index);
  res.json({ ok: true, count: index.length });
});

// ======================
// RETRIEVAL
// ======================
function retrieveTopK(index, queryEmbedding, k = 8) {
  return index
    .map((item) => ({
      item,
      score: cosineSim(item.embedding, queryEmbedding)
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

// ======================
// SUGGEST (STYLE + VARIETY)
// ======================
app.post("/suggest", async (req, res) => {
  const { tweetText, maxChars = 220 } = req.body;
  if (!tweetText) {
    return res.status(400).json({ ok: false, error: "tweetText required" });
  }

  const index = loadIndex();
  if (!index) {
    return res.status(400).json({
      ok: false,
      error: "Index not built. Call /build-index first."
    });
  }

  const normTweet = normalizeText(tweetText);
  const cacheKey = sha1(`${normTweet}::${maxChars}`);
  const cached = cacheGet(cacheKey);
  if (cached) {
    return res.json({ ok: true, replyOptions: [cached], mode: "pure_style_rag_cached" });
  }

  // Embed tweet (query)
  const qEmbedding = await embed(normTweet);

  // Retrieve replies similar in *style & intent*
  const top = retrieveTopK(index, qEmbedding, 8);

  // Use ONLY replies as style anchors
  const examples = top.map(({ item }) => `- ${item.reply}`).join("\n");

  // Anti-repetition hint: tell model which openers are "recently used"
  const recentOpeners = Array.from(RECENT_OPENERS.keys())
    .slice(-24)
    .filter(Boolean)
    .join(", ");

const systemPrompt = `
You write X replies as Mohamed.

Goal: sound like Mohamed's real replies. Short, human, not polished.

Hard style constraints:
- English only
- 1–2 short lines (prefer 6–18 words)
- No long explanations, no "advice thread" vibe
- Avoid these characters entirely: "—" "__" "•" "→"
- Avoid marketing/copywriter phrases: "grinding", "early users", "get value", "make sure", "sharing progress"
- Don't use filler openers (Exactly/True/Facts/100%)

Return JSON only: {"reply":"..."}
`.trim();

const userPrompt = `
These are real replies Mohamed wrote. Match the same vibe (casual, direct, quick):
${examples}

Tweet:
"${normTweet}"

Write ONE reply in Mohamed style.

Rules:
- <= ${maxChars} chars
- Prefer short sentences. Can be slightly witty.
- Ask a question only if the tweet clearly invites it.
- If relevant, you may add ONE small angle: dev/backend OR builder/founder. Don't force it.
- Do not use: "—" or "__" or bullet/list formatting.

Return JSON only:
{"reply":"..."}
`.trim();



  const completion = await client.chat.completions.create({
    model: "gpt-4.1-mini",
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt }
    ],
    temperature: 0.9, // more variety
    frequency_penalty: 0.55, // reduce repeated phrases
    presence_penalty: 0.35  // encourage new angles
  });

  const raw = completion.choices[0].message.content || "";
  const parsed = safeJsonParse(raw);

  let reply = parsed?.reply ?? raw;
  reply = clamp(reply, maxChars);

  // Clean repetitive filler openers
  reply = stripLeadingFiller(reply);
  reply = clamp(reply, maxChars);

  // If it becomes too short after stripping, fallback to original raw
  if (!reply || reply.length < 3) {
    reply = clamp(parsed?.reply || raw, maxChars);
  }

  // If opener is still repeatedly used, do a quick lightweight rewrite ONCE
  // (still using the model, but only in this rare case).
  const opener = extractOpener(reply);
  if (opener && isOpenerRecentlyUsed(opener)) {
    const rewritePrompt = `
Rewrite this reply in the SAME Mohamed style, same meaning, but start differently.
Reply must stay 1–2 short lines and <= ${maxChars} chars.
No generic openers.

Return JSON ONLY: {"reply":"..."}
Reply to rewrite:
"${reply}"
`.trim();

    const rewrite = await client.chat.completions.create({
      model: "gpt-4.1-mini",
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: rewritePrompt }
      ],
      temperature: 0.9,
      frequency_penalty: 0.6,
      presence_penalty: 0.4
    });

    const rraw = rewrite.choices[0].message.content || "";
    const rparsed = safeJsonParse(rraw);
    const r = clamp(stripLeadingFiller(rparsed?.reply ?? rraw), maxChars);
    if (r && r.length >= 3) reply = r;
  }

  // Hard fallback (rare)
  if (!reply) {
    reply = "Execution compounds. Overthinking doesn’t.";
  }

  // Track used opener to avoid repeating patterns
  markOpenerUsed(extractOpener(reply));

  // Cache final
  cacheSet(cacheKey, reply);

  reply = sanitizeReply(reply); 

  res.json({
    ok: true,
    replyOptions: [reply],
    mode: "pure_style_rag_variant"
  });
});

app.listen(process.env.PORT || 5050, () => {
  console.log("RAG server running on", process.env.PORT || 5050);
});
