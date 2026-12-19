"use strict";

// Reduce the dashboard's existing log stream to numeric cache events. A save can
// replace an older snapshot, so event counts never stand in for cache occupancy.
class ConversationActivity {
  constructor() {
    this.events = [];
    this.ram = null;
    this.evictions = null;
  }

  add({src, msg, t}) {
    if (src !== "eng") return;
    if (/^qwada (?:load: plan |serve: conversation cache on disk|generate: experts )/.test(msg)) {
      this.events = [];
      this.ram = this.evictions = null;
      return;
    }
    const s = /^qwada serve: (?:(?:warning|error): )?conversation cache: (.*)$/.exec(msg)?.[1];
    if (!s) return;
    const occupancy = /parked=(\d+) bytes=(\d+)(?: evictions=(\d+))?/.exec(s);
    if (occupancy) {
      this.ram = { count: +occupancy[1], bytes: +occupancy[2], t };
      if (occupancy[3]) this.evictions = +occupancy[3];
    }
    const tokens = /(\d+) tokens/.exec(s), ms = /([\d.]+) ms/.exec(s);
    const event = { t, tokens: tokens ? +tokens[1] : null, ms: ms ? +ms[1] : null };
    if (s.startsWith("restored ")) {
      event.label = s.includes("(checkpoint)") ? "Checkpoint" : "Restored";
      event.restore = true;
    } else if (s.startsWith("streamed ")) {
      event.label = "Saved to disk";
      event.blocks = Number(/(\d+) blocks reused/.exec(s)?.[1]);
      event.copied = Number(/(\d+) K\/V bytes copied/.exec(s)?.[1]);
    } else if (s.startsWith("parked ")) {
      event.label = s.includes("(to disk)") ? "Disk queued" : "Parked in RAM";
    } else if (/^idle capture \d+ tokens/.test(s)) {
      event.label = s.includes("(RAM and disk)") ? "RAM + disk" : s.includes("disk paused") ? "RAM · disk paused"
        : s.includes("disk skipped") ? "RAM · disk skipped" : "Idle capture";
      event.skipped = s.includes("disk skipped");
    } else if (s.startsWith("read ")) {
      event.label = "Disk read";
    } else if (s.includes("to disk between requests")) {
      event.label = "Disk queued";
    } else if (s.startsWith("paused ")) {
      event.label = "Paused";
    } else if (/skip|not parked|not written|not read|failed|discard/.test(s)) {
      event.label = s.includes("budget") ? "Over budget" : s.includes("below the minimum") ? "Too short"
        : s.includes("physical RAM") ? "RAM reserve" : "Skipped";
      event.skipped = true;
    } else if (s.startsWith("trimmed ")) {
      event.label = "RAM trimmed";
    } else return;
    const bytes = /snapshot_bytes=(\d+)|(\d+) bytes retained|snapshot (\d+) MiB/.exec(s);
    if (bytes) event.bytes = bytes[3] ? +bytes[3] * 1048576 : +(bytes[1] || bytes[2]);
    this.events.unshift(event);
    if (this.events.length > 50) this.events.pop();
  }
}
