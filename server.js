import express from "express";
import cors from "cors";
import fs from "fs";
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
  let dot = 0, na = 0, nb = 0;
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
  const t = text.trim();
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
function retrieveTopK(index, queryEmbedding, k = 6) {
  return index
    .map(item => ({
      item,
      score: cosineSim(item.embedding, queryEmbedding)
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

// ======================
// SUGGEST (PURE STYLE IMITATION)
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

  // Embed tweet (query)
  const qEmbedding = await embed(tweetText);

  // Retrieve replies similar in *style & intent*
  const top = retrieveTopK(index, qEmbedding, 6);

  // Use ONLY replies as style anchors
  const examples = top
    .map(({ item }) => `- ${item.reply}`)
    .join("\n");

  const systemPrompt = `
You are writing replies on X as Mohamed.

You must strictly imitate Mohamed’s real replying style
based ONLY on the provided examples.

Do NOT try to increase engagement.
Do NOT sound like an assistant, marketer, or copywriter.
Do NOT explain anything.

Write like a real human replying quickly while scrolling.
`.trim();

  const userPrompt = `
These are REAL replies Mohamed wrote before.
Study them carefully and imitate:
- tone
- sentence length
- structure
- when he asks questions vs when he doesn't

Examples:
${examples}

Now reply to this tweet exactly as Mohamed would:
"${tweetText}"

Rules:
- English only
- 1–2 short lines
- <= ${maxChars} characters
- No emojis unless examples use them
- No filler phrases
- Output JSON ONLY

{"reply":"..."}
`.trim();

  const completion = await client.chat.completions.create({
    model: "gpt-4.1-mini",
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt }
    ],
    temperature: 0.7,
    frequency_penalty: 0.35,
    presence_penalty: 0.2
  });

  const raw = completion.choices[0].message.content || "";

  let reply = "";
  try {
    const parsed = JSON.parse(raw);
    reply = parsed.reply || "";
  } catch {
    reply = raw;
  }

  reply = clamp(reply, maxChars);

  // Hard fallback (rare)
  if (!reply) {
    reply = "Execution compounds. Overthinking doesn’t.";
  }

  res.json({
    ok: true,
    replyOptions: [reply],
    mode: "pure_style_rag"
  });
});

app.listen(process.env.PORT || 5050, () => {
  console.log("RAG server running on", process.env.PORT || 5050);
});
