<script setup lang="ts">
// 设置页：DeepSeek 配置、本地模型面板、切分 / 检索 / 首次构建站点 / 清洗 / 调度配置、
// 调试显示开关、打开日志目录。保存走后端全量校验，逐字段展示错误。
import { computed, onMounted, reactive, ref, watch } from "vue";
import {
  NCard,
  NForm,
  NFormItem,
  NInput,
  NInputNumber,
  NButton,
  NSpace,
  NSwitch,
  NDivider,
  NAlert,
  NDynamicTags,
  NTimePicker,
  useMessage,
} from "naive-ui";
import { useSettingsStore } from "@/stores/settings";
import { useModelsStore } from "@/stores/models";
import { getLogDir } from "@/api/endpoints";
import { getBridge } from "@/api/bridge";
import ModelPanel from "@/components/ModelPanel.vue";
import type { LlmTestResult } from "@/api/types";

const settings = useSettingsStore();
const models = useModelsStore();
const message = useMessage();

// 本地编辑缓冲
const deepseek = reactive({ api_key: "", base_url: "", model: "" });
const chunking = reactive({ parent_max: 1500, child_max: 300, overlap: 50 });
const retrieval = reactive({ top_n: 20, top_k: 5, rerank_threshold: null as number | null, context_char_budget: 30000 });
const cleaning = reactive({ similarity_threshold: 0.9, noise_phrases: [] as string[], tracking_params: [] as string[] });
const scheduleTime = ref<number | null>(null); // 毫秒（当日 0 点起）
const debugDisplay = ref(false);

const testing = ref(false);
const testResult = ref<LlmTestResult | null>(null);
const savingSection = ref<string | null>(null);

function syncFromStore(): void {
  const s = settings.settings;
  if (!s) return;
  deepseek.api_key = s.deepseek.api_key;
  deepseek.base_url = s.deepseek.base_url;
  deepseek.model = s.deepseek.model;
  Object.assign(chunking, s.chunking);
  Object.assign(retrieval, s.retrieval);
  cleaning.similarity_threshold = s.cleaning.similarity_threshold;
  cleaning.noise_phrases = [...s.cleaning.noise_phrases];
  cleaning.tracking_params = [...s.cleaning.tracking_params];
  const [h, m] = s.schedule.time.split(":").map(Number);
  scheduleTime.value = (h * 60 + m) * 60 * 1000;
  debugDisplay.value = s.ui.debug_display;
}

watch(() => settings.settings, syncFromStore);

onMounted(async () => {
  await settings.load();
  syncFromStore();
  await models.load();
});

const err = (field: string) => settings.errorFor(field);

async function save(section: string, body: Record<string, unknown>): Promise<void> {
  savingSection.value = section;
  try {
    const ok = await settings.save(body);
    if (ok) message.success("已保存");
    else message.error("保存失败，请检查标红字段");
  } catch (e) {
    message.error((e as Error).message);
  } finally {
    savingSection.value = null;
  }
}

function saveDeepseek(): void {
  void save("deepseek", { deepseek: { api_key: deepseek.api_key, base_url: deepseek.base_url, model: deepseek.model } });
}
function saveChunking(): void {
  void save("chunking", { chunking: { ...chunking } });
}
function saveRetrieval(): void {
  void save("retrieval", { retrieval: { ...retrieval } });
}
function saveCleaning(): void {
  void save("cleaning", {
    cleaning: {
      similarity_threshold: cleaning.similarity_threshold,
      noise_phrases: cleaning.noise_phrases,
      tracking_params: cleaning.tracking_params,
    },
  });
}
function saveSchedule(): void {
  const total = Math.floor((scheduleTime.value ?? 0) / 60000);
  const hh = String(Math.floor(total / 60)).padStart(2, "0");
  const mm = String(total % 60).padStart(2, "0");
  void save("schedule", { schedule: { time: `${hh}:${mm}` } });
}
function saveUi(): void {
  void save("ui", { ui: { debug_display: debugDisplay.value } });
}

async function testConnection(): Promise<void> {
  testing.value = true;
  testResult.value = null;
  try {
    testResult.value = await settings.test({
      api_key: deepseek.api_key,
      base_url: deepseek.base_url,
      model: deepseek.model,
    });
  } catch (e) {
    testResult.value = { ok: false, message: (e as Error).message };
  } finally {
    testing.value = false;
  }
}

const sites = computed(() => settings.settings?.initial_build.sites ?? {});

async function openLogDir(): Promise<void> {
  const res = await getLogDir();
  const bridge = getBridge();
  if (bridge) await bridge.openLogDir(res.path);
  else message.info(`日志目录：${res.path}`);
}
</script>

<template>
  <div class="settings">
    <h2>设置</h2>

    <!-- DeepSeek -->
    <NCard title="DeepSeek 配置" class="section">
      <NForm label-placement="left" label-width="120">
        <NFormItem label="API Key" :validation-status="err('deepseek.api_key') ? 'error' : undefined" :feedback="err('deepseek.api_key')">
          <NInput v-model:value="deepseek.api_key" type="password" show-password-on="click" placeholder="留空表示未配置" />
        </NFormItem>
        <NFormItem label="Base URL" :validation-status="err('deepseek.base_url') ? 'error' : undefined" :feedback="err('deepseek.base_url')">
          <NInput v-model:value="deepseek.base_url" />
        </NFormItem>
        <NFormItem label="对话模型名称" :validation-status="err('deepseek.model') ? 'error' : undefined" :feedback="err('deepseek.model')">
          <NInput v-model:value="deepseek.model" />
        </NFormItem>
      </NForm>
      <NSpace>
        <NButton type="primary" :loading="savingSection === 'deepseek'" @click="saveDeepseek">保存</NButton>
        <NButton :loading="testing" @click="testConnection">测试连接</NButton>
      </NSpace>
      <NAlert v-if="testResult" :type="testResult.ok ? 'success' : 'error'" class="test-result">
        {{ testResult.ok ? "连接成功" : `连接失败：${testResult.category ?? testResult.message ?? "未知原因"}` }}
      </NAlert>
    </NCard>

    <!-- 本地模型 -->
    <NCard title="本地模型" class="section">
      <ModelPanel model-key="bge-m3" />
      <ModelPanel model-key="bge-reranker-v2-m3" />
    </NCard>

    <!-- 切分 -->
    <NCard title="切分配置" class="section">
      <NForm label-placement="left" label-width="160">
        <NFormItem label="Parent 长度上限" :validation-status="err('chunking.parent_max') ? 'error' : undefined" :feedback="err('chunking.parent_max')">
          <NInputNumber v-model:value="chunking.parent_max" :min="500" :max="8000" />
        </NFormItem>
        <NFormItem label="Child 长度上限" :validation-status="err('chunking.child_max') ? 'error' : undefined" :feedback="err('chunking.child_max')">
          <NInputNumber v-model:value="chunking.child_max" :min="100" :max="2000" />
        </NFormItem>
        <NFormItem label="相邻 Child 重叠" :validation-status="err('chunking.overlap') ? 'error' : undefined" :feedback="err('chunking.overlap')">
          <NInputNumber v-model:value="chunking.overlap" :min="0" />
        </NFormItem>
      </NForm>
      <NButton type="primary" :loading="savingSection === 'chunking'" @click="saveChunking">保存</NButton>
    </NCard>

    <!-- 检索 -->
    <NCard title="检索配置" class="section">
      <NForm label-placement="left" label-width="160">
        <NFormItem label="候选数 N" :validation-status="err('retrieval.top_n') ? 'error' : undefined" :feedback="err('retrieval.top_n')">
          <NInputNumber v-model:value="retrieval.top_n" :min="1" :max="100" />
        </NFormItem>
        <NFormItem label="保留数量 K" :validation-status="err('retrieval.top_k') ? 'error' : undefined" :feedback="err('retrieval.top_k')">
          <NInputNumber v-model:value="retrieval.top_k" :min="1" :max="20" />
        </NFormItem>
        <NFormItem label="rerank 阈值（可留空）" :validation-status="err('retrieval.rerank_threshold') ? 'error' : undefined" :feedback="err('retrieval.rerank_threshold')">
          <NInputNumber v-model:value="retrieval.rerank_threshold" :min="0" :max="1" :step="0.01" clearable />
        </NFormItem>
        <NFormItem label="上下文字符预算" :validation-status="err('retrieval.context_char_budget') ? 'error' : undefined" :feedback="err('retrieval.context_char_budget')">
          <NInputNumber v-model:value="retrieval.context_char_budget" :min="8000" :max="200000" />
        </NFormItem>
      </NForm>
      <NButton type="primary" :loading="savingSection === 'retrieval'" @click="saveRetrieval">保存</NButton>
    </NCard>

    <!-- 首次构建站点 -->
    <NCard title="首次构建站点" class="section">
      <div v-for="(site, host) in sites" :key="host" class="site-block">
        <NDivider>{{ host }}</NDivider>
        <div class="site-info">
          <div>路径前缀：{{ site.path_prefix }}</div>
          <div>关键字：{{ site.path_keywords.join("、") || "（无）" }}</div>
          <div>最大深度：{{ site.max_depth }}｜最大页数：{{ site.max_pages }}</div>
        </div>
      </div>
      <NAlert type="info" :show-icon="false">站点配置修改请通过知识库页的"重新执行首次构建"流程确认。</NAlert>
    </NCard>

    <!-- 清洗 -->
    <NCard title="清洗配置" class="section">
      <NForm label-placement="left" label-width="160">
        <NFormItem label="相似度阈值" :validation-status="err('cleaning.similarity_threshold') ? 'error' : undefined" :feedback="err('cleaning.similarity_threshold')">
          <NInputNumber v-model:value="cleaning.similarity_threshold" :min="0.5" :max="1" :step="0.01" />
        </NFormItem>
        <NFormItem label="噪声短语">
          <NDynamicTags v-model:value="cleaning.noise_phrases" />
        </NFormItem>
        <NFormItem label="跟踪参数">
          <NDynamicTags v-model:value="cleaning.tracking_params" />
        </NFormItem>
      </NForm>
      <NButton type="primary" :loading="savingSection === 'cleaning'" @click="saveCleaning">保存</NButton>
    </NCard>

    <!-- 调度 -->
    <NCard title="调度时间" class="section">
      <NForm label-placement="left" label-width="160">
        <NFormItem label="每日更新时间" :validation-status="err('schedule.time') ? 'error' : undefined" :feedback="err('schedule.time')">
          <NTimePicker v-model:value="scheduleTime" format="HH:mm" />
        </NFormItem>
      </NForm>
      <NButton type="primary" :loading="savingSection === 'schedule'" @click="saveSchedule">保存</NButton>
    </NCard>

    <!-- 其他 -->
    <NCard title="其他" class="section">
      <NSpace vertical>
        <div class="row">
          <span>调试显示（执行轨迹入口）</span>
          <NSwitch v-model:value="debugDisplay" @update:value="saveUi" />
        </div>
        <NButton @click="openLogDir">打开日志目录</NButton>
      </NSpace>
    </NCard>
  </div>
</template>

<style scoped>
.settings {
  padding: 24px;
  max-width: 900px;
}
.section {
  margin-bottom: 20px;
}
.test-result {
  margin-top: 12px;
}
.site-info {
  line-height: 1.8;
  font-size: 13px;
}
.row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  max-width: 400px;
}
</style>
