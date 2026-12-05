<script setup lang="ts">
// 引用来源列表：按编号升序、默认折叠，展开后显示每条的 Parent 原文快照。
// 标题为空用 URL；外链通过 Electron openExternal 打开，协议不受支持时提示。
import { computed, ref } from "vue";
import { NCollapse, NCollapseItem, NButton, NSpace, useMessage } from "naive-ui";
import type { Citation } from "@/api/types";
import { getBridge } from "@/api/bridge";

const props = defineProps<{ citations: Citation[] }>();
const message = useMessage();

const sorted = computed(() => [...props.citations].sort((a, b) => a.n - b.n));
const expanded = ref(false);

async function openLink(url: string): Promise<void> {
  const bridge = getBridge();
  if (bridge) {
    const result = await bridge.openExternal(url);
    if (!result.opened) {
      message.warning("该链接的协议不受支持，无法在浏览器中打开");
    }
  } else {
    window.open(url, "_blank", "noopener");
  }
}
</script>

<template>
  <div v-if="sorted.length" class="citation-list">
    <NButton text size="small" @click="expanded = !expanded">
      引用来源（{{ sorted.length }}）{{ expanded ? "收起" : "展开" }}
    </NButton>
    <NCollapse v-show="expanded" class="citations">
      <NCollapseItem v-for="c in sorted" :key="c.n" :name="String(c.n)">
        <template #header>
          <span class="cite-head">
            <span class="cite-n">[{{ c.n }}]</span>
            <span class="cite-title">{{ c.title || c.url }}</span>
            <span class="cite-site">{{ c.site }}</span>
          </span>
        </template>
        <div class="cite-body">
          <NSpace vertical size="small">
            <NButton text type="primary" size="small" @click="openLink(c.url)">在浏览器中打开原文</NButton>
            <pre class="cite-snapshot">{{ c.content }}</pre>
          </NSpace>
        </div>
      </NCollapseItem>
    </NCollapse>
  </div>
</template>

<style scoped>
.citation-list {
  margin-top: 8px;
}
.citations {
  margin-top: 6px;
}
.cite-head {
  display: inline-flex;
  gap: 8px;
  align-items: baseline;
}
.cite-n {
  font-weight: 600;
}
.cite-site {
  color: var(--n-text-color-3, #888);
  font-size: 12px;
}
.cite-snapshot {
  white-space: pre-wrap;
  word-break: break-word;
  background: var(--n-code-color, #f5f5f5);
  padding: 8px;
  border-radius: 4px;
  max-height: 320px;
  overflow: auto;
  font-size: 13px;
}
</style>
