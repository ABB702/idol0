// 设置 store：加载 / 保存设置，暴露调试显示开关，处理逐字段校验错误。

import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { getSettings, saveSettings, testLlm } from "@/api/endpoints";
import { ApiError } from "@/api/client";
import type { FieldError, LlmTestResult, Settings } from "@/api/types";

export const useSettingsStore = defineStore("settings", () => {
  const settings = ref<Settings | null>(null);
  const loading = ref(false);
  const saving = ref(false);
  /** 逐字段错误：field 点分路径 → FieldError。 */
  const fieldErrors = ref<Record<string, FieldError>>({});

  const debugDisplay = computed(() => settings.value?.ui.debug_display ?? false);
  const apiKeyConfigured = computed(() => settings.value?.deepseek.api_key_configured ?? false);

  async function load(): Promise<void> {
    loading.value = true;
    try {
      settings.value = await getSettings();
    } finally {
      loading.value = false;
    }
  }

  /**
   * 保存一个或多个分区。成功返回 true 并刷新本地设置；
   * 校验失败（422）返回 false 并填充 fieldErrors，不改动本地已存配置。
   */
  async function save(update: Record<string, unknown>): Promise<boolean> {
    saving.value = true;
    fieldErrors.value = {};
    try {
      settings.value = await saveSettings(update);
      return true;
    } catch (err) {
      if (err instanceof ApiError && err.status === 422) {
        const errors = (err.detail?.errors ?? []) as FieldError[];
        const map: Record<string, FieldError> = {};
        for (const e of errors) map[e.field] = e;
        fieldErrors.value = map;
        return false;
      }
      throw err;
    } finally {
      saving.value = false;
    }
  }

  async function test(body: { api_key?: string; base_url?: string; model?: string }): Promise<LlmTestResult> {
    return testLlm(body);
  }

  function errorFor(field: string): string | undefined {
    return fieldErrors.value[field]?.message;
  }

  return {
    settings,
    loading,
    saving,
    fieldErrors,
    debugDisplay,
    apiKeyConfigured,
    load,
    save,
    test,
    errorFor,
  };
});
