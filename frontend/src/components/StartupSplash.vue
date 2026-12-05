<script setup lang="ts">
// 启动页：展示后端启动进度与失败处置入口。
// - 启动中：显示已耗时秒数；
// - 启动失败：显示失败类别、"查看错误日志"、"重试启动"；
// - 数据库连接失败：显示主机 / 端口 / 库名 / 用户名与"重试连接"；
// - 后端断开：提示并提供重试。
import { computed, ref } from "vue";
import { NButton, NSpin, NResult, NCode, NModal } from "naive-ui";
import { useBackendStore } from "@/stores/backend";

const backend = useBackendStore();

const logs = ref<string[]>([]);
const showLogs = ref(false);

const dbFailed = computed(() => backend.db && backend.db.ok === false);

async function openLogs(): Promise<void> {
  logs.value = await backend.viewLogs();
  showLogs.value = true;
}
</script>

<template>
  <div class="splash">
    <!-- 启动失败 -->
    <NResult
      v-if="backend.phase === 'startup_failed'"
      status="error"
      title="后端启动失败"
      :description="backend.failureCategory ?? '未知原因'"
    >
      <template #footer>
        <NButton @click="openLogs">查看错误日志</NButton>
        <NButton type="primary" style="margin-left: 12px" @click="backend.retryStart()">重试启动</NButton>
      </template>
    </NResult>

    <!-- 数据库连接失败（后端已起但连不上库） -->
    <NResult
      v-else-if="dbFailed"
      status="warning"
      title="数据库连接失败"
      description="后端已启动，但无法连接到 PostgreSQL。"
    >
      <template #footer>
        <div class="db-info">
          <div>主机：{{ backend.db?.host ?? "未知" }}</div>
          <div>端口：{{ backend.db?.port ?? "未知" }}</div>
          <div>数据库：{{ backend.db?.name ?? "未知" }}</div>
          <div>用户名：{{ backend.db?.user ?? "未知" }}</div>
        </div>
        <NButton type="primary" @click="backend.retryDb()">重试连接</NButton>
      </template>
    </NResult>

    <!-- 后端断开 -->
    <NResult
      v-else-if="backend.phase === 'disconnected'"
      status="error"
      title="与后端的连接已断开"
      description="正在尝试重新连接……"
    >
      <template #footer>
        <NButton type="primary" @click="backend.retryStart()">重试启动</NButton>
      </template>
    </NResult>

    <!-- 启动中 -->
    <div v-else class="starting">
      <NSpin size="large" />
      <div class="title">正在启动 idol0……</div>
      <div class="elapsed">已耗时 {{ backend.elapsedSeconds }} 秒</div>
    </div>

    <NModal v-model:show="showLogs" preset="card" title="后端错误日志" style="width: 80vw; max-width: 900px">
      <NCode :code="logs.join('\n') || '（暂无日志）'" word-wrap />
    </NModal>
  </div>
</template>

<style scoped>
.splash {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100vh;
  width: 100vw;
}
.starting {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 16px;
}
.title {
  font-size: 18px;
  font-weight: 500;
}
.elapsed {
  color: var(--n-text-color-3, #888);
}
.db-info {
  margin-bottom: 12px;
  line-height: 1.8;
  text-align: left;
}
</style>
