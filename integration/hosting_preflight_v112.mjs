// Offline release preflight: fail closed, never provisions or modifies remote resources.
export function hostingPreflight(state){
 const issues=[];
 if(!state||typeof state!=='object'||Array.isArray(state))return {ready:false,issues:['missing_inspection'],authority:false};
 if(state.storage_rls!==true)issues.push('storage_rls_not_verified');
 if(state.prototype_bucket_exists!==true)issues.push('private_bucket_missing');
 if(state.prototype_bucket_public!==false)issues.push('bucket_privacy_not_verified');
 if(state.scoped_policy_review!==true)issues.push('policy_scope_not_reviewed');
 if(state.owner_read!==true||state.nonowner_denied!==true||state.anonymous_denied!==true||state.owner_write_denied!==true||state.revoked_denied!==true)issues.push('hosted_access_matrix_incomplete');
 if(state.unrelated_storage_unchanged!==true)issues.push('shared_project_isolation_not_verified');
 if(state.model_hash_verified!==true||state.browser_parity!==true)issues.push('release_integrity_not_verified');
 if(state.owner_approval!==true)issues.push('owner_approval_missing');
 return Object.freeze({ready:issues.length===0,issues:Object.freeze(issues),authority:false});
}
