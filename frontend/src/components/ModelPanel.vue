<script setup lang="ts">
// 单个本地模型信息区：模型名、路径、状态、运行设备、各操作按钮、下载源选项、进度、
// 排队中标注、磁盘不足提示、失败原因类别、测试加载 / 推理。下载中或加载中入口不可点。
import { computed, ref } from "vue";
import { NCard, NTag, NButton, NSpace, NSelect, NProgress, NAlert } from "naive-ui";
import type { DownloadSource, ModelKey, ModelStatus } from "@/api/types";
import { useModelsStore } from "@/stores/models";

const props = defineProps<{ modelKey: ModelKey }>();
const models = useModelsStore();

const SOURCES: { label: string; value: DownloadSource }[] = [
  { label: "ModelScope", value: "ModelScope" },
  { label: "hf-mirror", value: "hf-mirror" },
  { label: "Hugging Face 官方", value: "Hugging Face 官方" },
];

const source = ref<DownloadSource>("ModelScope");

const status = computed<ModelStatus | undefined>(() => models.statuses[props.modelKey]);
const progress = computed(() => models.progress[props.modelKey]);
const selftest = computed(() => models.selftest[props.modelKey]);

const busy = computed(() => {
  const s = status.value?.state;
  return s === "下载中" || s === "加载中";
});

const canDownload = computed(() => {
  const s = status.value?.state;
  return s === "未下载" || s === "下载已暂停" || s === "文件损坏";
});
const canPause = computed(() => status.value?.state === "下载中");
const canResume = computed(() => status.value?.state === "下载已暂停");
const canRedownload = computed(() => status.value?.state === "文件损坏");
const canReload = computed(() => {
  const s = status.value?.state;
  return s === "加载失败" || s === "已下载未加载";
});

const percent = computed(() => {
  const p = progress.value;
  if (p?.percent != null) return Math.round(p.percent * 10) / 10;
  const total = status.value?.total_mb;
  const pending = status.value?.pending_mb;
  if (total && pending != null && total > 0) return Math.round(((total - pending) / total) * 1000) / 10;
  return 0;
});

function stateType(state: string | undefined): "success" | "warning" | "error" | "info" | "default" {
  switch (state) {
    case "已就绪":
      return "success";
    case "下载已暂停":
    case "文件损坏":
    case "加载失败":
      return "error";
    case "下载中":
    case "加载中":
      return "info";
    default:
      return "default";
  }
}
</script>

<template>
  <NCard :title="modelKey" size="small" class="model-panel">
    <NSpace vertical size="medium">
      <div class="row">
        <span class="k">状态</span>
        <NSpace :size="6" align="center">
          <NTag size="small" :type="stateType(status?.state)">{{ status?.state ?? "加载中" }}</NTag>
          <NTag v-if="status?.queued" size="tiny" type="warning">排队中</NTag>
        </NSpace>
      </div>
      <div class="row">
        <span class="k">路径</span>
        <span class="v path">{{ status?.path ?? "—" }}</span>
      </div>
      <div class="row">
        <span class="k">运行设备</span>
        <span class="v">{{ status?.device_name ?? status?.device ?? "—" }}</span>
      </div>
      <div v-if="status?.source" class="row">
        <span class="k">下载源</span>
        <span class="v">{{ status.source }}</span>
      </div>

      <!-- 进度 -->
      <div v-if="status?.state === '下载中'" class="progress-block">
        <NProgress type="line" :percentage="percent" :indicator-placement="'inside'" />
        <div class="progress-meta">
          <span v-if="progress?.speed_mbps != null">{{ progress.speed_mbps.toFixed(1) }} MB/s</span>
          <span v-if="status.total_mb != null">
            {{ status.pending_mb != null ? (status.total_mb - status.pending_mb).toFixed(0) : "?" }} /
            {{ status.total_mb.toFixed(0) }} MB
          </span>
        </div>
      </div>

      <!-- 磁盘不足 -->
      <NAlert v-if="status?.disk_shortage" type="error" :show-icon="true">
        磁盘空间不足：需要 {{ status.disk_shortage.required_mb }} MB，可用 {{ status.disk_shortage.available_mb }} MB
      </NAlert>

      <!-- 失败原因 -->
      <NAlert v-if="status?.failure" type="error" :show-icon="true">
        {{ status.failure.category }}：{{ status.failure.message }}
      </NAlert>
      <NAlert v-if="status?.gpu_failure" type="warning" :show-icon="true">
        GPU 加载失败，已回退 CPU：{{ status.gpu_failure }}
      </NAlert>
      <NAlert v-if="status?.corrupted_files?.length" type="error">
        损坏文件：{{ status.corrupted_files.join("、") }}
      </NAlert>

      <!-- 下载源选择 -->
      <div class="row">
        <span class="k">下载源选择</span>
        <NSelect v-model:value="source" :options="SOURCES" size="small" style="width: 200px" :disabled="busy" />
      </div>

      <!-- 操作 -->
      <NSpace>
        <NButton size="small" :disabled="!canDownload || busy" @click="models.download(modelKey, source)">下载</NButton>
        <NButton size="small" :disabled="!canPause" @click="models.pause(modelKey)">暂停</NButton>
        <NButton size="small" :disabled="!canResume || busy" @click="models.resume(modelKey, source)">继续</NButton>
        <NButton size="small" :disabled="!canRedownload || busy" @click="models.redownload(modelKey, source)">重新下载</NButton>
        <NButton size="small" :disabled="!canReload || busy" @click="models.reload(modelKey)">重试加载</NButton>
        <NButton size="small" :disabled="busy" @click="models.runSelftest(modelKey)">测试加载 / 推理</NButton>
      </NSpace>

      <!-- 自检结果 -->
      <NAlert v-if="selftest" :type="selftest.ok ? 'success' : 'error'">
        <template v-if="selftest.ok">
          测试通过｜设备 {{ selftest.device ?? "—" }}｜耗时 {{ selftest.load_ms ?? "—" }} ms
        </template>
        <template v-else> 测试失败：{{ selftest.category ?? selftest.message ?? "未知原因" }} </template>
      </NAlert>
    </NSpace>
  </NCard>
</template>

<style scoped>
.model-panel {
  margin-bottom: 16px;
}
.row {
  display: flex;
  gap: 12px;
  align-items: center;
}
.k {
  width: 84px;
  color: var(--n-text-color-3, #888);
  flex-shrink: 0;
}
.v.path {
  word-break: break-all;
  font-size: 12px;
}
.progress-meta {
  display: flex;
  gap: 16px;
  font-size: 12px;
  color: var(--n-text-color-3, #888);
  margin-top: 4px;
}
</style>
