<script setup lang="ts">
// 日报页：按日期倒序列表（日期、结束状态、入库总数），详情（主题分组、出处编号、
// 丢弃统计、配额、要点），新日报提醒直到打开详情，导出 Markdown，重新生成总结。
import { computed, onMounted, onUnmounted } from "vue";
import {
  NCard,
  NList,
  NListItem,
  NTag,
  NButton,
  NSpace,
  NDivider,
  NEmpty,
  NSpin,
  useMessage,
} from "naive-ui";
import { useReportsStore } from "@/stores/reports";
import { getBridge } from "@/api/bridge";

const reports = useReportsStore();
const message = useMessage();

interface ReportTopic {
  topic: string;
  doc_count: number;
  chunk_count: number;
  quota: { pages: [number, number]; chunks: [number, number] } | null;
  docs: {
    n: number;
    title: string;
    site: string;
    url: string;
    author: string | null;
    published_at: string | null;
    summary: string | null;
    chunks: number;
  }[];
}

const report = computed(() => reports.current?.report as Record<string, unknown> | undefined);
const topics = computed<ReportTopic[]>(() => (report.value?.topics as ReportTopic[]) ?? []);
const keyPoints = computed<{ text: string; refs: number[] }[]>(() => (report.value?.key_points as never) ?? []);
const discardStats = computed<Record<string, number>>(() => (report.value?.discard_stats as never) ?? {});
const summaryText = computed(() => (report.value?.summary_text as string) ?? "");

onMounted(async () => {
  await reports.loadList();
  reports.subscribe();
});
onUnmounted(() => reports.dispose());

async function open(date: string, kind: "daily" | "initial"): Promise<void> {
  await reports.openReport(date, kind);
}

async function exportCurrent(): Promise<void> {
  const r = reports.current;
  if (!r) return;
  const date = (r.report as { date: string }).date;
  const kind = (r.report as { kind: "daily" | "initial" }).kind;
  const bridge = getBridge();
  if (!bridge) {
    message.info("导出功能需在桌面应用中使用");
    return;
  }
  // 先让后端渲染并写入用户选择的路径；这里用 saveFile 对话框取路径。
  const picked = await bridge.saveFile({ defaultPath: `report-${date}.md`, content: "" });
  if (!picked.ok || !picked.path) {
    if (picked.reason) message.error(`导出失败：${picked.reason}`);
    return;
  }
  try {
    await reports.exportMd(date, picked.path, kind);
    message.success("已导出");
  } catch (e) {
    message.error(`导出失败：${(e as Error).message}`);
  }
}

async function regen(): Promise<void> {
  const r = reports.current;
  if (!r) return;
  const date = (r.report as { date: string }).date;
  try {
    await reports.regenerate(date);
    message.success("已重新生成总结");
  } catch (e) {
    message.error((e as Error).message);
  }
}
</script>

<template>
  <div class="reports">
    <div class="list-pane">
      <h3>日报列表</h3>
      <NList hoverable clickable>
        <NListItem v-for="i in reports.items" :key="`${i.kind}-${i.date}`" @click="open(i.date, i.kind)">
          <NSpace align="center" :size="8">
            <NTag v-if="!i.viewed_at" type="error" size="tiny" round>新</NTag>
            <span>{{ i.date }}</span>
            <NTag size="tiny" :type="i.status === 'completed' ? 'success' : 'warning'">{{ i.status }}</NTag>
            <span class="count">入库 {{ i.total_docs }}</span>
          </NSpace>
        </NListItem>
      </NList>
      <NEmpty v-if="!reports.items.length" description="暂无日报" />
    </div>

    <div class="detail-pane">
      <NSpin v-if="reports.loading" />
      <NEmpty v-else-if="!report" description="选择左侧日报查看详情" />
      <template v-else>
        <div class="detail-head">
          <h3>{{ (report.date as string) }} 日报</h3>
          <NSpace>
            <NButton size="small" @click="regen">重新生成总结</NButton>
            <NButton size="small" type="primary" @click="exportCurrent">导出 Markdown</NButton>
          </NSpace>
        </div>

        <NCard v-if="summaryText" title="总结" size="small" class="block">{{ summaryText }}</NCard>

        <NCard v-for="t in topics" :key="t.topic" :title="`${t.topic}（${t.doc_count} 篇 / ${t.chunk_count} 块）`" size="small" class="block">
          <div v-if="t.quota" class="quota">
            配额｜页面 {{ t.quota.pages[0] }}/{{ t.quota.pages[1] }}｜块 {{ t.quota.chunks[0] }}/{{ t.quota.chunks[1] }}
          </div>
          <div v-for="d in t.docs" :key="d.n" class="doc">
            <div class="doc-title">[{{ d.n }}] {{ d.title }}</div>
            <div class="doc-meta">
              {{ d.site }}｜作者 {{ d.author ?? "未知" }}｜{{ d.published_at ?? "未知" }}
            </div>
            <div v-if="d.summary" class="doc-summary">{{ d.summary }}</div>
          </div>
        </NCard>

        <NCard v-if="keyPoints.length" title="今日要点" size="small" class="block">
          <ul>
            <li v-for="(k, i) in keyPoints" :key="i">
              {{ k.text }}
              <span class="refs">{{ k.refs.map((r) => `[${r}]`).join("") }}</span>
            </li>
          </ul>
        </NCard>

        <NCard title="丢弃统计" size="small" class="block">
          <NSpace>
            <NTag v-for="(count, cat) in discardStats" :key="cat" size="small">{{ cat }}：{{ count }}</NTag>
          </NSpace>
          <NDivider v-if="!Object.keys(discardStats).length" />
          <span v-if="!Object.keys(discardStats).length" class="hint">无丢弃记录</span>
        </NCard>
      </template>
    </div>
  </div>
</template>

<style scoped>
.reports {
  display: flex;
  height: 100%;
}
.list-pane {
  width: 280px;
  border-right: 1px solid var(--n-border-color, #eee);
  padding: 16px;
  overflow: auto;
}
.detail-pane {
  flex: 1;
  padding: 16px 24px;
  overflow: auto;
}
.detail-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.block {
  margin-bottom: 16px;
}
.quota {
  font-size: 13px;
  color: var(--n-text-color-3, #888);
  margin-bottom: 8px;
}
.doc {
  margin: 8px 0;
}
.doc-title {
  font-weight: 500;
}
.doc-meta {
  font-size: 12px;
  color: var(--n-text-color-3, #888);
}
.doc-summary {
  font-size: 13px;
  margin-top: 2px;
}
.refs {
  color: var(--n-text-color-3, #888);
}
.count {
  font-size: 12px;
  color: var(--n-text-color-3, #888);
}
</style>
