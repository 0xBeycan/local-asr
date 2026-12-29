import { describe, expect, it } from "vitest";

import { activeSegment, ago, bytes, clock, shortModel } from "./format";

describe("format", () => {
  it("clock", () => {
    expect(clock(0)).toBe("0:00");
    expect(clock(65.9)).toBe("1:05");
    expect(clock(3725)).toBe("1:02:05");
  });

  it("bytes", () => {
    expect(bytes(512)).toBe("512 B");
    expect(bytes(1536)).toBe("1.5 KB");
    expect(bytes(250 * 1024 * 1024)).toBe("250 MB");
  });

  it("ago", () => {
    expect(ago(1000, 1030)).toBe("just now");
    expect(ago(1000, 1000 + 7200)).toBe("2 h ago");
  });

  it("shortModel", () => {
    expect(shortModel("local/qwen3-asr-1.7b")).toBe("qwen3-asr-1.7b");
    expect(shortModel("openai/whisper-1")).toBe("openai/whisper-1");
  });

  it("activeSegment", () => {
    const segs = [
      { start: 0, end: 2 },
      { start: 3, end: 5 },
    ];
    expect(activeSegment(segs, 1)).toBe(0);
    expect(activeSegment(segs, 2.6)).toBe(-1);
    expect(activeSegment(segs, 4)).toBe(1);
    expect(activeSegment([], 1)).toBe(-1);
  });
});
