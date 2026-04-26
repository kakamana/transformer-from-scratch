"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type AttendResponse = {
  output: string;
  attention_weights_per_head: number[][][];
  n_heads: number;
  seq_len: number;
};

export default function Home() {
  const [input, setInput] = useState("3 1 4 1 5 9 2 6");
  const [resp, setResp] = useState<AttendResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [headIdx, setHeadIdx] = useState(0);

  async function run() {
    setLoading(true);
    try {
      const r = await fetch(`${API}/attend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sequence: input }),
      });
      setResp(await r.json());
      setHeadIdx(0);
    } finally {
      setLoading(false);
    }
  }

  const tokens = input.trim().split(/\s+/);
  const matrix = resp?.attention_weights_per_head?.[headIdx] ?? null;

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Attention Heatmap</h1>
      <p className="opacity-70 mb-6">
        Type a short token sequence and see what the encoder pays attention to,
        per head.
      </p>

      <div className="rounded-2xl border bg-white p-4">
        <label className="text-xs uppercase opacity-60">Input sequence</label>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          className="mt-2 w-full rounded-xl border px-3 py-2 font-mono text-sm"
          placeholder="3 1 4 1 5 9"
        />
        <button
          onClick={run}
          disabled={loading}
          className="mt-4 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
        >
          {loading ? "Attending..." : "Run attention"}
        </button>
      </div>

      {resp && matrix && (
        <>
          <div className="mt-6 grid grid-cols-2 gap-4">
            <Stat label="Output" value={resp.output} />
            <Stat label="Heads" value={String(resp.n_heads)} />
          </div>
          <div className="mt-6 rounded-2xl border bg-white p-4">
            <div className="flex items-center justify-between mb-2">
              <div className="text-xs uppercase opacity-60">
                Head {headIdx + 1} / {resp.n_heads}
              </div>
              <div className="flex gap-2">
                {Array.from({ length: resp.n_heads }, (_, i) => (
                  <button
                    key={i}
                    onClick={() => setHeadIdx(i)}
                    className={`rounded-lg px-2 py-1 text-xs border ${
                      i === headIdx ? "bg-black text-white" : "bg-white"
                    }`}
                  >
                    h{i + 1}
                  </button>
                ))}
              </div>
            </div>
            <Heatmap matrix={matrix} tokens={tokens} />
          </div>
        </>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border bg-white p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-lg font-semibold mt-1 font-mono break-all">{value}</div>
    </div>
  );
}

function Heatmap({ matrix, tokens }: { matrix: number[][]; tokens: string[] }) {
  const rows = matrix.length;
  const cols = matrix[0]?.length ?? 0;
  const cell = 28;
  const max = Math.max(...matrix.flat());
  return (
    <div className="overflow-x-auto">
      <div style={{ display: "grid", gridTemplateColumns: `60px repeat(${cols}, ${cell}px)` }}>
        <div />
        {tokens.slice(0, cols).map((t, j) => (
          <div key={j} className="text-[10px] text-center font-mono opacity-60">{t}</div>
        ))}
        {matrix.map((row, i) => (
          <>
            <div key={`l${i}`} className="text-[10px] font-mono opacity-60 text-right pr-2">
              {tokens[i]}
            </div>
            {row.map((v, j) => {
              const intensity = Math.min(1, v / Math.max(max, 1e-6));
              return (
                <div
                  key={`c${i}-${j}`}
                  title={v.toFixed(3)}
                  style={{
                    width: cell,
                    height: cell,
                    background: `rgba(0,0,0,${intensity.toFixed(3)})`,
                  }}
                />
              );
            })}
          </>
        ))}
      </div>
    </div>
  );
}
