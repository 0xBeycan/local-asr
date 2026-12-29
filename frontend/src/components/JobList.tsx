import { FileAudio, FileVideo, Trash2 } from "lucide-react";

import type { Job } from "../api";
import { ago, clock, shortModel } from "../format";
import { Card, StatusBadge, cx } from "./ui";

interface Props {
  jobs: Job[];
  selected: string | null;
  onSelect: (id: string) => void;
  onDelete: (job: Job) => void;
}

export function JobList({ jobs, selected, onSelect, onDelete }: Props) {
  return (
    <Card className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between px-4 pt-4 pb-2">
        <h2 className="text-sm font-semibold">Transcriptions</h2>
        <span className="text-xs text-zinc-500">{jobs.length}</span>
      </div>
      {jobs.length === 0 ? (
        <p className="px-4 pb-5 text-sm text-zinc-500">Nothing yet. Your files and their transcripts show up here.</p>
      ) : (
        <ul className="scroll-thin min-h-0 flex-1 space-y-1 overflow-y-auto px-2 pb-2">
          {jobs.map((job) => {
            const Icon = job.media === "video" ? FileVideo : FileAudio;
            const active = job.id === selected;
            return (
              <li key={job.id}>
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelect(job.id)}
                  onKeyDown={(e) => e.key === "Enter" && onSelect(job.id)}
                  className={cx(
                    "group relative w-full cursor-pointer rounded-xl px-3 py-2.5 text-left transition",
                    active ? "bg-accent-500/10 ring-1 ring-accent-500/30" : "hover:bg-zinc-100 dark:hover:bg-zinc-800/60",
                  )}
                >
                  <div className="flex items-center gap-2">
                    <Icon className="size-4 shrink-0 text-zinc-500" />
                    <span className="min-w-0 flex-1 truncate text-sm font-medium">{job.filename}</span>
                    <StatusBadge status={job.status} stage={job.stage} />
                  </div>
                  <div className="mt-1 flex items-center gap-2 pl-6 text-xs text-zinc-500">
                    <span className="truncate">{shortModel(job.model)}</span>
                    {job.duration ? <span>· {clock(job.duration)}</span> : null}
                    <span className="ml-auto shrink-0">{ago(job.created)}</span>
                  </div>
                  {job.status === "running" && (
                    <div className="mt-2 ml-6 h-1 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                      <div
                        className="h-full rounded-full bg-accent-500 transition-[width] duration-500"
                        style={{ width: `${Math.max(4, job.progress * 100)}%` }}
                      />
                    </div>
                  )}
                  <button
                    type="button"
                    aria-label={`Delete ${job.filename}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(job);
                    }}
                    className="absolute top-2 right-2 hidden rounded-lg bg-white p-1 text-zinc-500 shadow-sm group-hover:block hover:text-red-500 dark:bg-zinc-900"
                  >
                    <Trash2 className="size-3.5" />
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}
