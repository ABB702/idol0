<script setup lang="ts">
// 评测面板：展示一条 assistant 回复的评测状态与 6 维度分数。
// 状态：评测中 / 评测失败（重新评测）/ 未评测（无上下文 → 可手动评测）/ 未评测（回复未完成）/ 已完成。
// 分数两位小数 + 理由；unsupported_claim 标注"越高代表幻觉越严重"，其余"越高越好"。
import { computed } from "vue";
import { NButton, NTag, NTooltip, NSpace } from "naive-ui";
import type { ChatMessage } from "@/stores/chat";
import type { Evaluation, EvaluationResultPayload } from "@/api/types";
import { useEvalsStore } from "@/stores/evals";

const props = defineProps<{ message: ChatMessage }>();
const evals = useEvalsStore();

// 评测状态优先取事件里的实时状态，否则取消息初始加载的状态。
const evaluation = computed<Evaluation | null>(() => {
  return evals.get(props.message.id) ?? props.message.evaluation ?? null;
});

interface Dimension {
  key: keyof EvaluationResultPayload;
  reasonKey: keyof EvaluationResultPayload;
  label: string;
  higherIsWorse: boolean;
}

const DIMENSIONS: Dimension[] = [
  { key: "correctness", reasonKey: "correctness_reason", label: "正确性", higherIsWorse: false },
  { key: "groundedness", reasonKey: "groundedness_reason", label: "有据性", higherIsWorse: false },
  { key: "relevance", reasonKey: "relevance_reason", label: "相关性", higherIsWorse: false },
  { key: "completeness", reasonKey: "completeness_reason", label: "完整性", higherIsWorse: false },
  { key: "unsupported_claim", reasonKey: "unsupported_claim_reason", label: "无依据论断", higherIsWorse: true },
  { key: "conflict_disclosure", reasonKey: "conflict_disclosure_reason", label: "冲突披露", higherIsWorse: false },
];

const result = computed(() => evaluation.value?.result);

async function doEvaluate(): Promise<void> {
  await evals.evaluate(props.message.id);
}
</script>

<template>
  <div class="eval-panel">
    <!-- 评测中 -->
    <div v-if="evaluation?.state === 'running'" class="eval-status">
      <NTag size="small" type="info">评测中……</NTag>
    </div>

    <!-- 评测失败 -->
    <div v-else-if="evaluation?.state === 'failed'" class="eval-status">
      <NSpace align="center">
        <NTag size="small" type="error">评测失败</NTag>
        <NButton size="tiny" @click="doEvaluate">重新评测</NButton>
      </NSpace>
    </div>

    <!-- 未评测 -->
    <div v-else-if="evaluation?.state === 'not_evaluated'" class="eval-status">
      <template v-if="evaluation.reason === 'no_context'">
        <NButton size="tiny" @click="doEvaluate">评测此回答</NButton>
      </template>
      <template v-else-if="evaluation.reason === 'incomplete'">
        <span class="hint">回复未完成，暂不可评测</span>
      </template>
      <template v-else>
        <span class="hint">等待评测……</span>
      </template>
    </div>

    <!-- 已完成：6 维度 -->
    <div v-else-if="evaluation?.state === 'completed' && result" class="eval-result">
      <div v-for="d in DIMENSIONS" :key="d.key" class="dim">
        <NTooltip trigger="hover">
          <template #trigger>
            <span class="dim-head">
              <span class="dim-label">{{ d.label }}</span>
              <span class="dim-score">{{ result[d.key] }}</span>
              <span class="dim-note">{{ d.higherIsWorse ? "越高代表幻觉越严重" : "越高越好" }}</span>
            </span>
          </template>
          {{ result[d.reasonKey] }}
        </NTooltip>
      </div>
    </div>
  </div>
</template>

<style scoped>
.eval-panel {
  margin-top: 8px;
  border-top: 1px dashed var(--n-border-color, #e0e0e0);
  padding-top: 8px;
}
.hint {
  color: var(--n-text-color-3, #999);
  font-size: 12px;
}
.eval-result {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 6px 16px;
}
.dim-head {
  display: inline-flex;
  gap: 6px;
  align-items: baseline;
  font-size: 13px;
}
.dim-score {
  font-weight: 600;
}
.dim-note {
  color: var(--n-text-color-3, #999);
  font-size: 11px;
}
</style>
