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
const INDEX_PATH = "./index.json"; // stores {id, original, reply, embedding}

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

// Build embeddings once
app.post("/build-index", async (req, res) => {
  const data = loadDataset();

  const index = [];
  for (let i = 0; i < data.length; i++) {
    const row = data[i];
    const original = row.original?.text || "";
    const reply = row.reply?.text || "";

    // training "doc" for retrieval — include both
    const doc = `Tweet: ${original}\nReply: ${reply}`.trim();

    if (!original || !reply) continue;

    const embedding = await embed(doc);
    index.push({
      id: `${row.reply.tweetId}`,
      original,
      reply,
      embedding
    });

    if (i % 20 === 0) console.log("Indexed:", i);
  }

  saveIndex(index);
  res.json({ ok: true, count: index.length });
});

// Get top K similar examples
function retrieveTopK(index, queryEmbedding, k = 4) {
  const scored = index.map((item) => ({
    item,
    score: cosineSim(item.embedding, queryEmbedding)
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}

app.post("/suggest", async (req, res) => {
  const { tweetText, maxChars = 220 } = req.body;
  if (!tweetText) return res.status(400).json({ ok: false, error: "tweetText required" });

  const index = loadIndex();
  if (!index) return res.status(400).json({ ok: false, error: "Index not built. Call /build-index first." });

  // Embed query
  const qEmbed = await embed(`Tweet: ${tweetText}`);

  // Retrieve examples
  const top = retrieveTopK(index, qEmbed, 4);

  // Keep examples short (token optimized)
  const examples = top.map(({ item }) => `T: ${item.original}\nR: ${item.reply}`).join("\n\n");

  const prompt = `
You are writing Twitter replies in Mohamed's style.

Rules:
- English only
- 1–2 lines max
- <= ${maxChars} characters
- No generic AI vibe (avoid "Great point", "I think", "As an AI")
- Practical, founder-ish, slightly witty when fits
- Sometimes ask 1 sharp question
- No hard selling

Style examples (most similar):
${examples}

Now write 2 reply options to this tweet:
"${tweetText}"

Return ONLY JSON:
{"replyOptions":["...","..."]}
`.trim();

  const completion = await client.chat.completions.create({
    model: "gpt-4.1-mini",
    messages: [{ role: "user", content: prompt }],
    temperature: 0.8
  });

  const text = completion.choices[0].message.content || "";
  // naive JSON parse
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    json = { replyOptions: [text.slice(0, maxChars)] };
  }

  res.json({ ok: true, replyOptions: json.replyOptions || [] });
});

app.listen(process.env.PORT || 5050, () => {
  console.log("RAG server running on", process.env.PORT || 5050);
});
