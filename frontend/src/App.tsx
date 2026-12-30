import { AudioLines, Bot, Moon, Settings, Sun, TerminalSquare } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { ApiError, type Health, type Job, type Language, type Model, api } from "./api";
import { JobList } from "./components/JobList";
import { JobView } from "./components/JobView";
import { SettingsDialog } from "./components/SettingsDialog";
import { Upload, type UploadOptions } from "./components/Upload";
import { Button, Card, cx } from "./components/ui";

const OPTIONS_KEY = "local-asr.options";

function loadOptions(): UploadOptions {
  try {
    return { model: "", language: "", prompt: "", align: true, ...JSON.parse(localStorage.getItem(OPTIONS_KEY) ?? "{}") };
  } catch {
    return { model: "", language: "", prompt: "", align: true };
  }
}

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [languages, setLanguages] = useState<Language[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [options, setOptions] = useState<UploadOptions>(loadOptions);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dark, setDark] = useState(document.documentElement.classList.contains("dark"));

  const refresh = useCallback(
    () =>
      Promise.all([api.health(), api.models(), api.languages(), api.jobs()])
        .then(([h, m, l, j]) => {
          setHealth(h);
          setModels(m);
          setLanguages(l);
          setJobs(j);
          setError(null);
          setOptions((o) => (o.model && m.some((x) => x.id === o.model) ? o : { ...o, model: h.default_model }));
        })
        .catch((e: unknown) => {
          if (e instanceof ApiError && e.status === 401) {
            setError("This server needs an access token. Add it in Settings.");
            setSettingsOpen(true);
          } else {
            setError(e instanceof Error ? e.message : String(e));
          }
        }),
    [],
  );

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const busy = jobs.some((j) => j.status === "queued" || j.status === "running");
  useEffect(() => {
    const timer = setInterval(
      () =>
        api
          .jobs()
          .then(setJobs)
          .catch(() => undefined),
      busy ? 1000 : 5000,
    );
    return () => clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    localStorage.setItem(OPTIONS_KEY, JSON.stringify(options));
  }, [options]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("local-asr.theme", dark ? "dark" : "light");
  }, [dark]);

  async function submit(files: File[]) {
    setError(null);
    try {
      let first: Job | null = null;
      for (const file of files) {
        const job = await api.createJob(file, options);
        first ??= job;
      }
      setJobs(await api.jobs());
      if (first) setSelected(first.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function remove(job: Job) {
    await api.deleteJob(job.id);
    if (selected === job.id) setSelected(null);
    setJobs(await api.jobs());
  }

  const current = jobs.find((j) => j.id === selected) ?? null;
  const openRouterReady = Boolean(health?.openrouter.key);

  return (
    <div className="flex h-full flex-col">
      <div className="pointer-events-none fixed inset-x-0 top-0 -z-10 h-80 bg-[radial-gradient(60%_100%_at_50%_0%,rgb(139_92_246/0.14),transparent)]" />
      <header className="flex items-center gap-3 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="rounded-xl bg-gradient-to-br from-accent-500 to-fuchsia-500 p-2 text-white shadow-lg shadow-accent-500/25">
            <AudioLines className="size-5" />
          </div>
          <div>
            <div className="text-[15px] leading-tight font-semibold">local-asr</div>
            <div className="text-xs leading-tight text-zinc-500">speech to text, on your machine</div>
          </div>
        </div>
        <div className="ml-auto flex items-center gap-1">
          {health && (
            <span className="mr-2 hidden items-center gap-1.5 text-xs text-zinc-500 sm:flex">
              <span className="size-2 rounded-full bg-emerald-500" />v{health.version}
              {health.device && <span title="Where the local models run">· {health.device}</span>}
            </span>
          )}
          <a href="/docs" target="_blank" rel="noreferrer">
            <Button variant="ghost">
              <TerminalSquare className="size-4" />
              <span className="hidden sm:inline">API</span>
            </Button>
          </a>
          <Button variant="ghost" aria-label="Toggle theme" onClick={() => setDark(!dark)}>
            {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </Button>
          <Button variant="ghost" aria-label="Settings" onClick={() => setSettingsOpen(true)}>
            <Settings className="size-4" />
          </Button>
        </div>
      </header>

      {error && (
        <div className="mx-5 mb-3 rounded-xl border border-red-500/30 bg-red-500/5 px-4 py-2.5 text-sm text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      <main className="flex min-h-0 flex-1 flex-col gap-4 px-5 pb-5 lg:flex-row">
        <aside className="flex min-h-0 w-full shrink-0 flex-col gap-4 lg:w-[23rem]">
          <Upload
            models={models}
            languages={languages}
            options={options}
            onOptions={setOptions}
            onSubmit={submit}
            openRouterReady={openRouterReady}
          />
          <JobList jobs={jobs} selected={selected} onSelect={setSelected} onDelete={remove} />
        </aside>

        <section className="flex min-h-[60vh] min-w-0 flex-1 flex-col lg:min-h-0">
          {current ? <JobView key={current.id} job={current} /> : <Welcome origin={window.location.origin} />}
        </section>
      </main>

      <SettingsDialog
        open={settingsOpen}
        health={health}
        onClose={() => setSettingsOpen(false)}
        onSaved={() => {
          setSettingsOpen(false);
          void refresh();
        }}
      />
    </div>
  );
}

function Welcome({ origin }: { origin: string }) {
  const curl = `curl ${origin}/api/v1/audio/transcriptions \\
  -F file=@talk.mp3 \\
  -F model=local/qwen3-asr-1.7b \\
  -F response_format=verbose_json`;
  return (
    <Card className="flex flex-1 flex-col items-center justify-center p-8 text-center">
      <div className="mb-4 rounded-2xl bg-accent-500/10 p-4 text-accent-600 dark:text-accent-400">
        <AudioLines className="size-8" />
      </div>
      <h1 className="text-xl font-semibold">Drop a file to get its transcript</h1>
      <p className="mt-2 max-w-md text-sm text-zinc-500">
        Local Qwen3-ASR models run on this machine and keep your audio here. OpenRouter models are one setting away.
        Every transcript comes as text, subtitles (SRT, VTT) and JSON with word times.
      </p>
      <div className="mt-8 w-full max-w-xl text-left">
        <div className="mb-2 flex items-center gap-2 text-xs font-medium text-zinc-500">
          <Bot className="size-4" /> For agents and scripts: the same API as OpenRouter
        </div>
        <pre className={cx("scroll-thin overflow-x-auto rounded-xl bg-zinc-900 p-4 text-xs leading-relaxed text-zinc-100")}>
          {curl}
        </pre>
        <p className="mt-2 text-xs text-zinc-500">
          OpenAI and OpenRouter SDKs work with base URL <code className="font-mono">{origin}/api/v1</code>. Full
          reference at <a className="underline" href="/docs">/docs</a>.
        </p>
      </div>
    </Card>
  );
}
