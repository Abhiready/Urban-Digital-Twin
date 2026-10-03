export default function SetupNotice({ kind, message, missing = [], onRetry }) {
  return (
    <div className="setup">
      {kind === "offline" ? (
        <>
          <h1>The API isn't answering</h1>
          <p>The dashboard needs the FastAPI backend on port 8000. Start it from the project root:</p>
          <pre>uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000</pre>
          <p className="small">Error: {message}</p>
        </>
      ) : (
        <>
          <h1>Build the city data first</h1>
          <p>The backend is running but the processed data and trained model aren't there yet. Run the pipeline once (needs internet the first time, about 15–30 minutes):</p>
          <pre>python -m ml.pipeline.run_all</pre>
          <p>Missing:</p>
          <ul>{missing.map((m) => <li key={m}>{m}</li>)}</ul>
          <p className="small">Then reload the backend data with <code>POST /api/reload</code> or restart uvicorn.</p>
        </>
      )}
      <button className="btn" onClick={onRetry}>Check again</button>
    </div>
  );
}
