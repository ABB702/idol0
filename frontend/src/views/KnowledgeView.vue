<script setup lang="ts">
// 知识库页：概览统计、首次构建进度（至少每 5 秒刷新）、重新执行首次构建（确认框，
// 任务进行中不可用）、立即执行每日更新及被拒绝原因提示、嵌入模型未就绪提示、入库暂停提示。
import { computed, onMounted, onUnmounted } from "vue";
import {
  NCard,
  NGrid,
  NGi,
  NStatistic,
  NButton,
  NProgress,
  NAlert,
  NPopconfirm,
  NSpace,
  NTag,
  useMessage,
} from "naive-ui";
import { useKnowledgeStore } from "@/stores/knowledge";
import type { UpdateRunRejectCode } from "@/api/types";

const kb = useKnowledgeStore();
const message = useMessage();

let timer: ReturnType<typeof setInterval> | null = null;

const REJECT_MESSAGES: Record<UpdateRunRejectCode, string> = {
  already_done_today: "今日已完成更新",
  initial_not_done: "首次构建尚未完成",
  embedding_not_ready: "嵌入模型未就绪",
  task_running: "已有构建或更新任务正在执行",
};

const building = computed(() => kb.build?.state === "running" || kb.build?.state === "waiting");
const taskRunning = computed(() => building.value);

const buildProgress = computed(() => {
  const p = kb.build?.progress as { percent?: number; pages?: number; max_pages?: number } | null;
  if (!p) return 0;
  if (typeof p.percent === "number") return Math.round(p.percent * 10) / 10;
  if (p.pages != null && p.max_pages) return Math.round((p.pages / p.max_pages) * 1000) / 10;
  return 0;
});

onMounted(async () => {
  await Promise.all([kb.loadOverview(), kb.loadBuild(), kb.loadUpdates()]);
  kb.subscribe();
  // 首次构建进度至少每 5 秒刷新
  timer = setInterval(() => {
    if (building.value) void kb.loadBuild();
  }, 5000);
});

onUnmounted(() => {
  if (timer) clearInterval(timer);
  kb.dispose();
});

async function doRebuild(): Promise<void> {
  try {
    await kb.rebuild();
    message.success("已开始重新构建");
  } catch (e) {
    message.error((e as Error).message);
  }
}

async function doUpdate(): Promise<void> {
  try {
    const rejected = await kb.triggerUpdate();
    if (rejected == null) {
      message.success("已触发每日更新");
    } else {
      const r = typeof rejected === "string" ? { code: rejected } : rejected;
      let text = REJECT_MESSAGES[r.code] ?? "无法执行更新";
      if (r.code === "already_done_today" && "completed_at" in r && r.completed_at) {
        text += `（完成时间 ${new Date(r.completed_at).toLocaleString()}）`;
      }
      message.warning(text);
    }
  } catch (e) {
    message.error((e as Error).message);
  }
}
</script>

<template>
  <div class="knowledge">
    <h2>知识库</h2>

    <NAlert v-if="kb.embeddingPaused" type="warning" class="banner">
      无法生成向量，入库已暂停。嵌入模型就绪后会自动继续。
    </NAlert>
    <NAlert v-if="kb.build && !kb.build.embedding_ready" type="warning" class="banner">
      嵌入模型未就绪，知识库更新已暂缓。
      <RouterLink to="/settings">前往设置</RouterLink>
    </NAlert>
    <NAlert v-if="kb.updateFailed" type="error" closable class="banner" @close="kb.updateFailed = null">
      {{ kb.updateFailed }}
      <NButton text size="small" type="primary" @click="doUpdate">手动重试</NButton>
    </NAlert>

    <!-- 概览 -->
    <NCard title="概览统计" class="section">
      <NAlert v-if="kb.overviewError" type="error">
        加载失败
        <NButton text size="small" type="primary" @click="kb.loadOverview()">重试</NButton>
      </NAlert>
      <NGrid v-else-if="kb.overview" :cols="2" :x-gap="16">
        <NGi><NStatistic label="文档总数" :value="kb.overview.total_documents" /></NGi>
        <NGi><NStatistic label="Child_Chunk 总数" :value="kb.overview.total_child_chunks" /></NGi>
      </NGrid>
      <div v-if="kb.overview && !kb.overviewError" class="by-topic">
        <h4>按主题</h4>
        <NSpace>
          <NTag v-for="(s, topic) in kb.overview.by_topic" :key="topic" size="small">
            {{ topic }}：{{ s.documents }} 篇 / {{ s.child_chunks }} 块
          </NTag>
        </NSpace>
      </div>
    </NCard>

    <!-- 首次构建 -->
    <NCard title="首次构建" class="section">
      <NSpace vertical>
        <div>
          状态：<NTag size="small">{{ kb.build?.state ?? "—" }}</NTag>
        </div>
        <NProgress v-if="building" type="line" :percentage="buildProgress" />
        <NPopconfirm :disabled="taskRunning" @positive-click="doRebuild">
          <template #trigger>
            <NButton :disabled="taskRunning">重新执行首次构建</NButton>
          </template>
          确定重新执行首次构建？将替换首次构建批次的文档。
        </NPopconfirm>
      </NSpace>
    </NCard>

    <!-- 每日更新 -->
    <NCard title="每日更新" class="section">
      <NSpace vertical>
        <NButton type="primary" :disabled="taskRunning" @click="doUpdate">立即执行每日更新</NButton>
        <div v-if="kb.updates.length" class="updates">
          <div v-for="run in kb.updates.slice(0, 5)" :key="run.id" class="update-row">
            <NTag size="tiny">{{ run.kind === "daily" ? "每日" : "首次" }}</NTag>
            <span>{{ run.run_date }}</span>
            <NTag size="tiny" :type="run.status === 'completed' ? 'success' : run.status === 'failed' ? 'error' : 'warning'">
              {{ run.status }}
            </NTag>
          </div>
        </div>
      </NSpace>
    </NCard>
  </div>
</template>

<style scoped>
.knowledge {
  padding: 24px;
  max-width: 900px;
}
.section {
  margin-bottom: 20px;
}
.banner {
  margin-bottom: 16px;
}
.by-topic {
  margin-top: 16px;
}
.update-row {
  display: flex;
  gap: 8px;
  align-items: center;
  margin: 4px 0;
}
</style>
