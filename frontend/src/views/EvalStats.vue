<script setup lang="ts">
// 评测统计视图：最近 7 天与 30 天的各维度平均分与样本数；无数据显示"暂无数据"。
import { computed, onMounted } from "vue";
import { NCard, NGrid, NGi, NStatistic, NEmpty, NSpin } from "naive-ui";
import { useEvalsStore } from "@/stores/evals";
import type { EvalWindowStats } from "@/api/types";

const evals = useEvalsStore();

const DIMENSION_LABELS: Record<string, string> = {
  correctness: "正确性",
  groundedness: "有据性",
  relevance: "相关性",
  completeness: "完整性",
  unsupported_claim: "无依据论断",
  conflict_disclosure: "冲突披露",
};

onMounted(() => {
  void evals.loadStats();
});

const windows = computed(() => {
  if (!evals.stats) return [];
  return [
    { title: "最近 7 天", data: evals.stats.last_7_days },
    { title: "最近 30 天", data: evals.stats.last_30_days },
  ];
});

function hasData(w: EvalWindowStats): boolean {
  return w.count > 0;
}
</script>

<template>
  <div class="eval-stats">
    <h2>评测统计</h2>
    <NSpin v-if="evals.loadingStats" />
    <template v-else>
      <NCard v-for="w in windows" :key="w.title" :title="`${w.title}（样本数 ${w.data.count}）`" class="window-card">
        <NEmpty v-if="!hasData(w.data)" description="暂无数据" />
        <NGrid v-else :cols="3" :x-gap="16" :y-gap="16">
          <NGi v-for="(label, key) in DIMENSION_LABELS" :key="key">
            <NStatistic :label="label" :value="w.data.averages[key] ?? '—'" />
          </NGi>
        </NGrid>
      </NCard>
    </template>
  </div>
</template>

<style scoped>
.eval-stats {
  padding: 24px;
}
.window-card {
  margin-bottom: 16px;
}
</style>
