import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const { indexRank, parseRank } = await server.ssrLoadModule("/src/compute/parseRank.ts");
  const { compare, spread } = await server.ssrLoadModule("/src/compute/analysis.ts");
  const alloc = (idx, addr, size, alloc_us, free_us) => ({
    idx, addr, size, alloc_us, free_us, free_requested_us: -1, top_frame_idx: 0, stack_idx: idx,
  });
  const a = { rank: 0, total_reserved: 10, total_allocated: 5 };
  const b = { rank: 1, total_reserved: 20, total_allocated: 0 };
  assert.deepEqual(spread([a, b, { ...b, rank: 2 }], "total_reserved"),
    { min: 10, max: 20, gap: 10, lowest: [0], highest: [1, 2] });
  const diff = compare({0: a, 1: b}, {0: {...a, total_allocated: 0}, 2: {...b, rank:2}});
  assert.deepEqual(diff.map((r) => r.delta("total_allocated")), [-5, null, null]);
  const ir = indexRank(JSON.stringify({
    summary: a, timeline: { time_min: 50, time_max: 150, peak_bytes: 999, allocation_count: 4 },
    frame_pool: [["train", "foo.py", 10], ["block", "bar.py", 11]],
    stack_pool: [[0], [0,1], [1], [1,0]], segments: [],
    trace_events: [50,70,80,90,100,120,150].map((time_us) => ({time_us})),
    top_allocations: [alloc(0,1,999,50,90), alloc(1,1,100,100,120),
      alloc(2,2,70,80,-1), alloc(3,3,20,120,150)],
  }));
  const read = (opts) => parseRank(ir, 0, opts).data;
  const outline = read({layoutLimit:-1});
  assert.equal(outline.stackPool.length, 0);
  assert.ok(outline.timelineAllocs.every((x) => x.isHidden));
  const region = read({layoutLimit:-1, region:[90,110]});
  assert.deepEqual([...region.stackByIdentity.keys()], ["1-100", "2-80"]);
  assert.equal(region.stackPool[0], undefined);
  assert.deepEqual([...region.stackPool[1]], [0,1]);
  assert.equal(region.flame.totalWeight, 100*10 + 70*20);
  assert.equal(read({layoutLimit:1, region:[90,110]}).topAllocations[0].alloc_us, 100);
  const full = read({layoutLimit:0});
  assert.equal(full.stackByIdentity.size, 4);
  const color = (data) => {
    const off = data.timelineAllocs.find((x) => x.addr === 2).stripOffset * 7;
    return data.stripBuffer.slice(off+4, off+7);
  };
  assert.deepEqual(color(region), color(full));
  const { stageLanes, firstVisible, indexUsage } = await server.ssrLoadModule("/src/compute/regions.ts");
  const { regionCache } = await server.ssrLoadModule("/src/compute/regionCache.ts");
  const { preview } = await server.ssrLoadModule("/src/compute/preview.ts");
  const lanes = stageLanes([{start:11,end:18}, {start:0,end:20}, {start:0,end:10}, {start:2,end:5}]);
  assert.deepEqual(lanes.map(row=>row.length), [1,2,1]);
  assert.equal(firstVisible(lanes[1],10),0);
  assert.equal(firstVisible(lanes[1],11),1);
  assert.equal(firstVisible(lanes[1],19),2);
  const usage = indexUsage([
    {time_us:1, action:"free_completed", size:64},
    {time_us:2, action:"alloc", size:256},
    {time_us:2, action:"free_requested", size:256},
    {time_us:3, action:"free_completed", size:256},
    {time_us:5, action:"alloc", size:32},
  ], 160);
  assert.deepEqual(usage(2,3),{peak:384,volume:256,released:256,net:0,live:128});
  assert.deepEqual(usage(3,4),{peak:384,volume:0,released:256,net:-256,live:128});
  assert.deepEqual(usage(4,4),{peak:128,volume:0,released:0,net:0,live:128});
  assert.equal(usage(1,5).net,-32);
  assert.equal(usage(2,2).peak,384);
  assert.equal(await preview(new Blob(["bad data"]),0),null);
  full.summary.block_count = 0;
  const cache = regionCache();
  cache.put("full",full);
  assert.equal(cache.get("full"),full);
  assert.equal(cache.get("other"),undefined);
  cache.clear();
  assert.equal(cache.get("full"),undefined);
  const small = regionCache(1);
  small.put("full",full);
  assert.equal(small.get("full"),undefined);
  console.log("Rank comparison, regional stacks, lifetimes, address reuse and colors passed");
} finally {
  await server.close();
}
