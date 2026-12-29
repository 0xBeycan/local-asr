import type { ButtonHTMLAttributes, ReactNode } from "react";

import type { JobStatus } from "../api";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

type Variant = "primary" | "ghost" | "outline" | "danger";

const variants: Record<Variant, string> = {
  primary:
    "bg-accent-600 text-white shadow-sm shadow-accent-600/20 hover:bg-accent-500 disabled:bg-zinc-300 disabled:text-zinc-500 dark:disabled:bg-zinc-800",
  ghost: "text-zinc-600 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100",
  outline:
    "border border-zinc-300 text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800",
  danger: "text-red-600 hover:bg-red-500/10 dark:text-red-400",
};

export function Button({
  variant = "outline",
  className,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      type="button"
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-xl px-3 py-2 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-500 disabled:cursor-not-allowed",
        variants[variant],
        className,
      )}
      {...props}
    />
  );
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <section
      className={cx(
        "rounded-2xl border border-zinc-200 bg-white/80 shadow-sm backdrop-blur dark:border-zinc-800/80 dark:bg-zinc-900/60",
        className,
      )}
    >
      {children}
    </section>
  );
}

const statusStyle: Record<JobStatus, string> = {
  queued: "bg-zinc-500/10 text-zinc-600 dark:text-zinc-400",
  running: "bg-accent-500/15 text-accent-600 dark:text-accent-400",
  done: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  error: "bg-red-500/15 text-red-700 dark:text-red-400",
  canceled: "bg-zinc-500/10 text-zinc-500",
};

export function StatusBadge({ status, stage }: { status: JobStatus; stage?: string }) {
  const label = status === "running" && stage ? stage : status;
  return (
    <span className={cx("rounded-full px-2 py-0.5 text-[11px] font-medium capitalize", statusStyle[status])}>
      {label}
    </span>
  );
}

export function Label({ children, hint }: { children: ReactNode; hint?: ReactNode }) {
  return (
    <div className="mb-1.5 flex items-baseline justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
      <span>{children}</span>
      {hint ? <span className="font-normal">{hint}</span> : null}
    </div>
  );
}

export const field =
  "w-full rounded-xl border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 outline-none transition focus:border-accent-500 focus:ring-2 focus:ring-accent-500/25 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100";
