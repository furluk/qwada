"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../web/cache.js"), "utf8");
const Activity = vm.runInNewContext(source + "\nConversationActivity");
const add = (c, msg) => c.add({src: "eng", t: 123, msg: "qwada serve: conversation cache: " + msg});

test("only explicit readings update RAM occupancy, even on repeated disk writes", () => {
  const c = new Activity();
  add(c, "parked 12345 tokens in 422.1 ms; parked=4 bytes=4021480000 evictions=2 snapshot_bytes=1073741824 reused_kv_bytes=0");
  for (let i = 0; i < 2; i++)
    add(c, "streamed 13000 tokens to disk in 41.5 ms, 3 blocks reused, 8800000000 K/V bytes copied");
  assert.equal(c.ram.count, 4);
  assert.equal(c.ram.bytes, 4021480000);
  assert.equal(c.evictions, 2);
  assert.equal(c.events[0].blocks, 3);
  assert.equal(c.events[0].copied, 8800000000);
  add(c, "restored 12345 tokens (checkpoint) in 70.9 ms; parked=3 bytes=3430000000");
  assert.equal(c.events[0].restore, true);
  assert.equal(c.events[0].ms, 70.9);
  assert.equal(c.ram.count, 3);
  assert.equal(c.evictions, 2);
});

test("recent events are bounded, exclude prompt text and reset on model load", () => {
  const c = new Activity();
  for (let i = 0; i < 60; i++) add(c, "idle capture 9000 tokens (RAM and disk) in 43.8 ms, 4096 bytes retained, 0 K/V bytes reused");
  add(c, "skip parking (snapshot 8193 MiB exceeds available budget)");
  add(c, "idle capture skipped (<private path>)");
  assert.equal(c.events.length, 50);
  assert.equal(c.events[0].skipped, true);
  assert.equal(c.events[1].bytes, 8193 * 1048576);
  assert.equal(c.events[2].bytes, 4096);
  assert.doesNotMatch(JSON.stringify(c), /private/);
  c.add({src: "eng", msg: "qwada serve: conversation cache on disk: path"});
  assert.equal(c.events.length, 0);
  assert.equal(c.ram, null);
});
