import {verifyPlan,continuePlan} from './route-plan-v85.mjs';
// The V85 verifier intentionally accepts valid prefixes; this stricter contract binds an expected budget.
export function verifyBudgetedPlan(start,goal,plan,expectedBudget){
 return Number.isInteger(expectedBudget)&&expectedBudget>=1&&expectedBudget<=128&&verifyPlan(start,goal,plan)&&plan.steps.length===Math.min(plan.distance,expectedBudget);
}
export function continueBudgetedPlan(start,goal,plan,expectedBudget,nextBudget=64){
 if(!verifyBudgetedPlan(start,goal,plan,expectedBudget))return {status:'invalid',steps:[],authority:false};
 return continuePlan(start,goal,plan,nextBudget);
}
