// 日报 store：列表、详情、导出、重新生成总结、标记已读。订阅 report_ready 事件更新提醒。

import { defineStore } from "pinia";
import { ref } from "vue";
import {
  listReports,
  getReport,
  exportReport,
  regenerateSummary,
  markReportViewed,
} from "@/api/endpoints";
import type { ReportListItem, StoredReport } from "@/api/types";
import { useEventsStore } from "./events";

export const useReportsStore = defineStore("reports", () => {
  const items = ref<ReportListItem[]>([]);
  const unviewed = ref(0);
  const current = ref<StoredReport | null>(null);
  const loading = ref(false);

  let unsub: (() => void) | null = null;

  async function loadList(): Promise<void> {
    const res = await listReports();
    items.value = res.reports;
    unviewed.value = res.unviewed;
  }

  async function openReport(date: string, kind: "daily" | "initial" = "daily"): Promise<void> {
    loading.value = true;
    try {
      current.value = await getReport(date, kind);
      // 标记已读
      const res = await markReportViewed(date, kind);
      unviewed.value = res.unviewed;
      const item = items.value.find((i) => i.date === date && i.kind === kind);
      if (item) item.viewed_at = new Date().toISOString();
    } finally {
      loading.value = false;
    }
  }

  async function regenerate(date: string): Promise<void> {
    current.value = await regenerateSummary(date);
  }

  async function exportMd(date: string, path: string, kind: "daily" | "initial" = "daily"): Promise<void> {
    await exportReport(date, path, kind);
  }

  function subscribe(): void {
    if (unsub) return;
    const events = useEventsStore();
    unsub = events.on("report_ready", () => void loadList());
  }

  function dispose(): void {
    unsub?.();
    unsub = null;
  }

  return {
    items,
    unviewed,
    current,
    loading,
    loadList,
    openReport,
    regenerate,
    exportMd,
    subscribe,
    dispose,
  };
});
