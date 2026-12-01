import { useCallback, useEffect, useState } from 'react';
import { Award, Play, ThumbsUp } from 'lucide-react';

interface ModelEval {
  model_id: string;
  is_simulated: boolean;
  avg_score: number;
  pass_rate_pct: number;
  avg_latency_ms: number;
  total_cost_usd: number;
  elo: number;
  cases: { case_id: string; category: string; metric: string; score: number; passed: boolean }[];
}

export default function App() {
  const [report, setReport] = useState<{ models: ModelEval[]; disclaimer: string } | null>(null);
  const [elo, setElo] = useState<Record<string, number>>({});

  const runBenchmark = useCallback(async () => {
    const [r, lb] = await Promise.all([
      fetch('/api/v1/evals/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt_template: 'Answer accurately and strictly follow schema: {prompt}' }),
      }).then((x) => x.json()),
      fetch('/api/v1/leaderboard').then((x) => x.json()),
    ]);
    setReport(r);
    setElo(lb.elo_leaderboard);
  }, []);

  useEffect(() => { void runBenchmark(); }, [runBenchmark]);

  const vote = async (winner: 'a' | 'b' | 'tie') => {
    const res = await fetch('/api/v1/arena/vote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_a: 'arena-frontier-sim', model_b: 'arena-balanced-sim', winner }),
    }).then((x) => x.json());
    setElo(res.elo_leaderboard);
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Award size={19} /></div>
          <div>
            <h1>ModelArena Evaluation Suite</h1>
            <p>JSON Schema · Hallucination Grounding · Retrieval Recall/MRR · Tool Accuracy · Elo Leaderboard</p>
          </div>
        </div>
        <button className="btn primary" onClick={() => void runBenchmark()}><Play size={14} /> Run Benchmark Suite</button>
      </header>

      {report && (
        <>
          <div className="card" style={{ borderColor: 'var(--accent)', fontSize: 12, color: 'var(--muted)' }}>
            <span className="badge warn" style={{ marginRight: 8 }}>SIMULATED BENCHMARK</span>
            {report.disclaimer}
          </div>

          <div className="card">
            <strong>Model Benchmark Leaderboard</strong>
            <table>
              <thead><tr><th>Model</th><th>Pass Rate</th><th>Avg Score</th><th>Latency</th><th>Est Cost</th><th>Elo</th></tr></thead>
              <tbody>
                {report.models.map((m) => (
                  <tr key={m.model_id}>
                    <td className="mono">{m.model_id}</td>
                    <td><span className={`badge ${m.pass_rate_pct >= 75 ? 'ok' : 'err'}`}>{m.pass_rate_pct}%</span></td>
                    <td className="mono">{m.avg_score}</td>
                    <td className="mono">{m.avg_latency_ms} ms</td>
                    <td className="mono">${m.total_cost_usd.toFixed(6)}</td>
                    <td className="mono">{elo[m.model_id] ?? m.elo}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid-2">
            <div className="card">
              <strong>Per-Category Breakdown ({report.models[0]?.model_id})</strong>
              <table>
                <thead><tr><th>Case</th><th>Category</th><th>Metric</th><th>Score</th><th>Status</th></tr></thead>
                <tbody>
                  {report.models[0]?.cases.map((c) => (
                    <tr key={c.case_id}>
                      <td className="mono">{c.case_id}</td>
                      <td>{c.category}</td>
                      <td className="mono">{c.metric}</td>
                      <td className="mono">{c.score}</td>
                      <td><span className={`badge ${c.passed ? 'ok' : 'err'}`}>{c.passed ? 'PASS' : 'FAIL'}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card">
              <strong>Pairwise Human Arena Voting</strong>
              <p style={{ fontSize: 13, color: 'var(--muted)' }}>Compare <code>arena-frontier-sim</code> vs <code>arena-balanced-sim</code> and update live Elo ratings:</p>
              <div className="row">
                <button className="btn" onClick={() => void vote('a')}><ThumbsUp size={13} /> Frontier Wins</button>
                <button className="btn" onClick={() => void vote('tie')}>Tie</button>
                <button className="btn" onClick={() => void vote('b')}><ThumbsUp size={13} /> Balanced Wins</button>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
