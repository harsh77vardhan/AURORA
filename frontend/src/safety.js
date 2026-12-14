/**
 * Deterministic red-flag symptom evaluation matching docs/FRONTEND_SAFETY_SPEC.md.
 * Must run locally in the browser so urgent escalation works even offline.
 */
export function getUrgentTriggers(answers) {
  if (!answers || typeof answers !== "object") return [];
  const triggers = [];
  if (answers.vision === "sudden") triggers.push("vision");
  if (answers.pain === "strong") triggers.push("pain");
  if (answers.injury === "yes") triggers.push("injury");
  if (answers.chemical === "yes") triggers.push("chemical");
  return triggers;
}

export function evaluateUrgentSymptoms(answers) {
  return getUrgentTriggers(answers).length > 0;
}
