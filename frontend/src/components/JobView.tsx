import { AlertTriangle, Check, Copy, Download, Loader2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { type Job, type Transcript, api, authedUrl } from "../api";
import { activeSegment, clock, shortModel } from "../format";
import { Button, Card, StatusBadge, cx } from "./ui";

const FORMATS = ["txt", "srt", "vtt", "json"] as const;

export function JobView({ job }: { job: Job }) {
  const [transcript, setTranscript] = useState<Transcript | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [copied, setCopied] = useState(false);
  const player = useRef<HTMLMediaElement | null>(null);
  const list = useRef<HTMLOListElement>(null);

  // The parent keys this view by job id, so state starts empty for each job; the transcript loads once it is done.
  useEffect(() => {
    if (job.status !== "done") return;
    let live = true;
    api.transcript(job.id).then((t) => live && setTranscript(t));
    return () => {
      live = false;
    };
  }, [job.id, job.status]);

  useEffect(() => {
    let url: string | null = null;
    let live = true;
    authedUrl(`/api/jobs/${job.id}/media`).then((u) => {
      url = u;
      if (live) setMediaUrl(u);
    });
    return () => {
      live = false;
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [job.id]);

  const segments = useMemo(() => transcript?.segments ?? [], [transcript]);
  const active = useMemo(() => activeSegment(segments, time), [segments, time]);

  useEffect(() => {
    if (active < 0) return;
    list.current?.children[active]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [active]);

  function seek(t: number) {
    if (!player.current) return;
    player.current.currentTime = t;
    void player.current.play();
  }

  async function download(fmt: (typeof FORMATS)[number]) {
    const url = await authedUrl(`/api/jobs/${job.id}/download/${fmt}`);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${job.filename.replace(/\.[^.]+$/, "")}.${fmt}`;
    a.click();
    if (url.startsWith("blob:")) setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function copy() {
    if (!transcript) return;
    await navigator.clipboard.writeText(segments.map((s) => s.text).join("\n") || transcript.text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  const mediaProps = {
    src: mediaUrl ?? undefined,
    controls: true,
    preload: "metadata" as const,
    onTimeUpdate: (e: { currentTarget: HTMLMediaElement }) => setTime(e.currentTarget.currentTime),
  };

  return (
    <Card className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <header className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-200 px-5 py-3.5 dark:border-zinc-800">
        <h2 className="min-w-0 flex-1 truncate text-base font-semibold">{job.filename}</h2>
        <StatusBadge status={job.status} stage={job.stage} />
        <div className="flex w-full flex-wrap gap-x-4 gap-y-0.5 text-xs text-zinc-500">
          <span>{shortModel(job.model)}</span>
          {job.duration ? <span>{clock(job.duration)}</span> : null}
          {transcript?.language || job.language ? (
            <span className="uppercase">{transcript?.language ?? job.language}</span>
          ) : null}
          {job.cost ? <span>${job.cost.toFixed(4)}</span> : null}
          {job.started && job.finished ? <span>took {Math.round(job.finished - job.started)} s</span> : null}
        </div>
      </header>

      <div className="border-b border-zinc-200 bg-zinc-50/60 p-3 dark:border-zinc-800 dark:bg-black/20">
        {job.media === "video" ? (
          <video
            ref={(el) => {
              player.current = el;
            }}
            className="mx-auto max-h-[38vh] w-full rounded-xl bg-black"
            {...mediaProps}
          />
        ) : (
          <audio
            ref={(el) => {
              player.current = el;
            }}
            className="w-full"
            {...mediaProps}
          />
        )}
      </div>

      {job.status === "done" ? (
        <>
          <div className="flex flex-wrap items-center gap-1.5 px-4 py-2.5">
            <Button variant="ghost" onClick={copy} disabled={!transcript}>
              {copied ? <Check className="size-4 text-emerald-500" /> : <Copy className="size-4" />}
              {copied ? "Copied" : "Copy"}
            </Button>
            <span className="mx-1 h-5 w-px bg-zinc-200 dark:bg-zinc-800" />
            {FORMATS.map((fmt) => (
              <Button key={fmt} variant="ghost" onClick={() => download(fmt)} className="uppercase">
                <Download className="size-3.5" />
                {fmt}
              </Button>
            ))}
          </div>
          <ol ref={list} className="scroll-thin min-h-0 flex-1 space-y-0.5 overflow-y-auto px-3 pb-4">
            {!transcript ? (
              <li className="flex items-center gap-2 p-3 text-sm text-zinc-500">
                <Loader2 className="size-4 animate-spin" /> Loading transcript…
              </li>
            ) : segments.length === 0 ? (
              <li className="p-3 text-sm text-zinc-500">No speech was found in this file.</li>
            ) : (
              segments.map((s, i) => (
                <li key={s.id}>
                  <button
                    type="button"
                    onClick={() => seek(s.start)}
                    className={cx(
                      "flex w-full gap-3 rounded-xl px-3 py-2 text-left transition",
                      i === active ? "bg-accent-500/12 ring-1 ring-accent-500/25" : "hover:bg-zinc-100 dark:hover:bg-zinc-800/50",
                    )}
                  >
                    <span className="w-12 shrink-0 pt-0.5 font-mono text-xs text-accent-600 tabular-nums dark:text-accent-400">
                      {clock(s.start)}
                    </span>
                    <span className="text-[15px] leading-relaxed">{s.text}</span>
                  </button>
                </li>
              ))
            )}
          </ol>
        </>
      ) : job.status === "error" ? (
        <div className="m-5 flex gap-3 rounded-xl border border-red-500/30 bg-red-500/5 p-4 text-sm text-red-700 dark:text-red-300">
          <AlertTriangle className="size-5 shrink-0" />
          <div>
            <div className="font-medium">Transcription failed</div>
            <div className="mt-1 break-words opacity-90">{job.error}</div>
          </div>
        </div>
      ) : job.status === "canceled" ? (
        <p className="p-6 text-sm text-zinc-500">This job was canceled.</p>
      ) : (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 p-10 text-center">
          <Loader2 className="size-7 animate-spin text-accent-500" />
          <div className="text-sm font-medium capitalize">{job.status === "queued" ? "Waiting in line" : job.stage}</div>
          <div className="h-1.5 w-56 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
            <div
              className="h-full rounded-full bg-accent-500 transition-[width] duration-500"
              style={{ width: `${Math.max(3, job.progress * 100)}%` }}
            />
          </div>
          {job.stage === "loading model" && (
            <p className="max-w-sm text-xs text-zinc-500">
              The first run downloads the model (a few GB). Later runs start right away.
            </p>
          )}
        </div>
      )}
    </Card>
  );
}
