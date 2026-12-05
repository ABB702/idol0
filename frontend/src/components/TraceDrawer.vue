<script setup lang="ts">
// 执行轨迹抽屉：展示路由结果、全部检索查询（标注"原始问题"/"改写查询"，改写失败标注）、
// 命中子块与来源路、rerank 分数（两位小数）、所用 Parent 的文档标题、各步耗时毫秒。
// 直接回答路径的检索步骤显示为"未执行"。
import { computed } from "vue";
import { NDrawer, NDrawerContent, NSpin, NTag, NEmpty, NTimeline, NTimelineItem } from "naive-ui";
import { useTraceStore } from "@/stores/trace";
import type { TraceStep } from "@/api/types";

const trace = useTraceStore();

const steps = computed<TraceStep[]>(() => trace.trace?.steps ?? []);

function statusTag(status: string): { type: "success" | "warning" | "error" | "default"; text: string } {
  switch (status) {
    case "success":
      return { type: "success", text: "成功" };
    case "failed":
      return { type: "error", text: "失败" };
    case "skipped":
      return { type: "default", text: "未执行" };
    default:
      return { type: "warning", text: status };
  }
}

/** 把 detail 里的结构化字段渲染为可读文本。 */
function detailLines(step: TraceStep): string[] {
  const d = step.detail;
  if (!d || typeof d !== "object") return [];
  const lines: string[] = [];
  for (const [k, v] of Object.entries(d)) {
    if (v == null) continue;
    lines.push(`${k}：${typeof v === "object" ? JSON.stringify(v) : String(v)}`);
  }
  return lines;
}
</script>

<template>
  <NDrawer :show="trace.visible" :width="520" @update:show="(v) => !v && trace.close()">
    <NDrawerContent title="执行轨迹" closable>
      <NSpin v-if="trace.loading" />
      <NEmpty v-else-if="!trace.trace || !trace.trace.trace" description="没有该回复的执行轨迹" />
      <NTimeline v-else>
        <NTimelineItem
          v-for="step in steps"
          :key="step.idx"
          :type="statusTag(step.status).type === 'default' ? 'default' : statusTag(step.status).type"
        >
          <template #header>
            <span class="step-head">
              <span class="step-name">{{ step.name }}</span>
              <NTag size="tiny" :type="statusTag(step.status).type">{{ statusTag(step.status).text }}</NTag>
              <span class="step-ms">{{ step.duration_ms }} ms</span>
            </span>
          </template>
          <div v-if="step.error" class="step-error">{{ step.error }}</div>
          <ul v-if="detailLines(step).length" class="detail">
            <li v-for="(line, i) in detailLines(step)" :key="i">{{ line }}</li>
          </ul>
        </NTimelineItem>
      </NTimeline>
    </NDrawerContent>
  </NDrawer>
</template>

<style scoped>
.step-head {
  display: inline-flex;
  gap: 8px;
  align-items: baseline;
}
.step-name {
  font-weight: 600;
}
.step-ms {
  color: var(--n-text-color-3, #999);
  font-size: 12px;
}
.step-error {
  color: #d03050;
  font-size: 13px;
  margin: 4px 0;
}
.detail {
  margin: 4px 0 0;
  padding-left: 18px;
  font-size: 13px;
  color: var(--n-text-color-2, #555);
}
</style>
