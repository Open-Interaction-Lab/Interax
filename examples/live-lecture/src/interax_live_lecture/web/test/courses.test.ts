import assert from "node:assert/strict";
import { test } from "node:test";
import { type Course, coursesNote, matchingClips, offeredCourses } from "../src/courses.ts";

const pointers = { id: "07-1", title: "指针与地址", steps: 6, pictured: true };
const offered: Course[] = [
  { id: "cs1501", title: "C++ 程序设计", clips: [pointers, { id: "08-1", title: "Class 的构造", steps: 5, pictured: false }] },
  { id: "robot-nav", title: "机器人导航", clips: [] },
];

test("courses: the server's list is taken, and a server without one offers none", async () => {
  const answering = async () => ({ ok: true, json: async () => ({ courses: offered }) }) as Response;
  assert.deepEqual(await offeredCourses("lecture/courses", answering), offered);
  // A server that only names its courses has nothing to look into.
  const naming = async () => ({ ok: true, json: async () => ({ courses: [{ id: "a", title: "甲" }] }) }) as Response;
  assert.deepEqual(await offeredCourses("lecture/courses", naming), [{ id: "a", title: "甲", clips: [] }]);
  assert.deepEqual(await offeredCourses("lecture/courses", async () => ({ ok: false }) as Response), []);
  assert.deepEqual(await offeredCourses("lecture/courses", async () => { throw new Error("offline"); }), []);
});

test("courses: the note says what a lecture draws its animations from", () => {
  assert.equal(coursesNote([], offered), "未加载课程：2 门课可选，不选则每一页都现场画");
  assert.equal(coursesNote(["cs1501"], offered), "已预加载 1 门：讲课以这些课的素材为底");
});

test("courses: a course's animations are found by what their titles hold", () => {
  assert.deepEqual(matchingClips(offered[0].clips, " class "), [offered[0].clips[1]]);
  assert.deepEqual(matchingClips(offered[0].clips, "指针"), [pointers]);
  assert.deepEqual(matchingClips(offered[0].clips, ""), offered[0].clips);
});
