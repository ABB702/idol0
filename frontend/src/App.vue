<script setup lang="ts">
// 应用外壳：启动页与主界面切换（后端首次就绪后 1 秒内）；主界面含导航、
// 全局 ModelBanner、日报新提醒徽标；初始化全局事件流与各 store 订阅。
import { computed, onMounted, onUnmounted, ref, watch } from "vue";
import { RouterView, useRouter } from "vue-router";
import {
  NConfigProvider,
  NMessageProvider,
  NLayout,
  NLayoutSider,
  NLayoutContent,
  NMenu,
  NBadge,
  zhCN,
  dateZhCN,
} from "naive-ui";
import { h } from "vue";
import StartupSplash from "@/components/StartupSplash.vue";
import ModelBanner from "@/components/ModelBanner.vue";
import { useBackendStore } from "@/stores/backend";
import { useEventsStore } from "@/stores/events";
import { useModelsStore } from "@/stores/models";
import { useSettingsStore } from "@/stores/settings";
import { useReportsStore } from "@/stores/reports";
import { useEvalsStore } from "@/stores/evals";

const backend = useBackendStore();
const events = useEventsStore();
const models = useModelsStore();
const settings = useSettingsStore();
const reports = useReportsStore();
const evals = useEvalsStore();
const router = useRouter();

const showMain = ref(false);
let readyTimer: ReturnType<typeof setTimeout> | null = null;

// 后端就绪（且数据库可用）后 1 秒内进入主界面。
const ready = computed(() => backend.phase === "ready" && backend.db?.ok !== false);

watch(
  ready,
  (isReady) => {
    if (isReady && !showMain.value) {
      readyTimer = setTimeout(async () => {
        showMain.value = true;
        // 进入主界面后启动全局事件流与各 store 订阅
        events.start();
        models.subscribe();
        evals.subscribe();
        await Promise.all([settings.load(), models.load(), reports.loadList()]);
        reports.subscribe();
      }, 300);
    }
  },
  { immediate: true },
);

const activeKey = computed(() => router.currentRoute.value.name as string);

const menuOptions = computed(() => [
  { label: "聊天", key: "chat" },
  { label: "知识库", key: "knowledge" },
  {
    label: () =>
      h("span", [
        "日报",
        reports.unviewed > 0
          ? h(NBadge, { value: reports.unviewed, style: "margin-left:6px" })
          : null,
      ]),
    key: "reports",
  },
  { label: "评测统计", key: "evals" },
  { label: "设置", key: "settings" },
]);

function onMenu(key: string): void {
  void router.push(`/${key}`);
}

onMounted(() => {
  backend.init();
});

onUnmounted(() => {
  if (readyTimer) clearTimeout(readyTimer);
  backend.dispose();
  events.stop();
  models.dispose();
  evals.dispose();
  reports.dispose();
});
</script>

<template>
  <NConfigProvider :locale="zhCN" :date-locale="dateZhCN">
    <NMessageProvider>
      <StartupSplash v-if="!showMain" />
      <NLayout v-else has-sider style="height: 100vh">
        <NLayoutSider bordered :width="180" content-style="padding-top: 12px;">
          <NMenu :value="activeKey" :options="menuOptions" @update:value="onMenu" />
        </NLayoutSider>
        <NLayoutContent content-style="display:flex; flex-direction:column; height:100%;">
          <ModelBanner />
          <div class="view-wrap">
            <RouterView />
          </div>
        </NLayoutContent>
      </NLayout>
    </NMessageProvider>
  </NConfigProvider>
</template>

<style>
html,
body,
#app {
  margin: 0;
  height: 100%;
}
.view-wrap {
  flex: 1;
  min-height: 0;
  overflow: hidden;
}
</style>
