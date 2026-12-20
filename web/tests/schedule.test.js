import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  ScheduleError,
  fetchSchedule,
  makeSamplingTimesteps,
  parseSchedule,
  roundHalfToEven,
} from "../src/inference/schedule.js";

const schedulePayload = JSON.parse(
  readFileSync(
    new URL("../public/models/schedule.json", import.meta.url),
    "utf8",
  ),
);

test("schedule JSON parses float32 alpha_bar and all saved tables", () => {
  const schedule = parseSchedule(schedulePayload);
  assert.equal(schedule.T, 1000);
  assert.equal(schedule.numTimesteps, 1000);
  assert.equal(schedule.betaStart, 0.0001);
  assert.equal(schedule.betaEnd, 0.02);
  assert.ok(schedule.alphaBar instanceof Float32Array);
  assert.equal(schedule.alphaBar.length, 1000);
  assert.match(schedule.samplingStepSemantics, /num_steps - 1 transitions/);
  assert.equal(schedule.alphaBar[0], Math.fround(schedulePayload.alpha_bar[0]));
  assert.equal(schedule.alphaBar[999], Math.fround(schedulePayload.alpha_bar[999]));

  for (const steps of [10, 20, 50, 200]) {
    const actual = schedule.getTimesteps(steps);
    assert.ok(actual instanceof Int32Array);
    assert.deepEqual(Array.from(actual), schedulePayload.sampling_timesteps[steps]);
    assert.equal(actual.length, steps);
    assert.equal(actual[0], 999);
    assert.equal(actual.at(-1), 0);
    assert.equal(new Set(actual).size, actual.length);
    for (let index = 1; index < actual.length; index += 1) {
      assert.ok(actual[index] < actual[index - 1]);
    }
  }
  assert.equal(schedule.getTimesteps(10).length - 1, 9);
  assert.equal(schedule.getTimesteps(20).length - 1, 19);
  assert.equal(schedule.getTimesteps(50).length - 1, 49);
  assert.equal(schedule.getTimesteps(200).length - 1, 199);
});

test("JavaScript makeSamplingTimesteps reproduces Python-saved schedules", () => {
  for (const steps of [10, 20, 50, 200]) {
    assert.deepEqual(
      Array.from(makeSamplingTimesteps(steps, 1000)),
      schedulePayload.sampling_timesteps[String(steps)],
    );
  }
  assert.deepEqual(Array.from(makeSamplingTimesteps(1, 1000)), [999, 0]);
  assert.deepEqual(Array.from(makeSamplingTimesteps(1000, 1000)), [
    ...Array.from({ length: 1000 }, (_, index) => 999 - index),
  ]);
});

test("roundHalfToEven matches torch round tie behavior", () => {
  assert.equal(roundHalfToEven(0.5), 0);
  assert.equal(roundHalfToEven(1.5), 2);
  assert.equal(roundHalfToEven(2.5), 2);
  assert.equal(roundHalfToEven(-0.5), 0);
  assert.equal(roundHalfToEven(-1.5), -2);
});

test("invalid schedules fail clearly", () => {
  assert.throws(() => makeSamplingTimesteps(0, 1000), ScheduleError);
  assert.throws(() => makeSamplingTimesteps(10, 1), ScheduleError);
  assert.throws(
    () =>
      parseSchedule({
        ...schedulePayload,
        sampling_timesteps: { 10: [999, 998, 997] },
      }),
    /must have 10 time points/,
  );
});

test("fetchSchedule uses the provided fetch implementation", async () => {
  let fetchedUrl = null;
  const schedule = await fetchSchedule("https://example.test/schedule.json", {
    fetchImpl: async (url) => {
      fetchedUrl = url;
      return {
        ok: true,
        status: 200,
        async json() {
          return schedulePayload;
        },
      };
    },
  });
  assert.equal(fetchedUrl, "https://example.test/schedule.json");
  assert.equal(schedule.alphaBar.length, 1000);
});
