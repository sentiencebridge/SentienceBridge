# Shared-project prototype preflight — experimental only

Production inspection (read-only): existing project ACTIVE_HEALTHY; zero storage buckets and zero storage policies were returned. Do not apply the disposable test fixture or broad adversarial policies to a hosted project.

Proposed deployment: private bucket genesis-prototype, separate private owner configuration (no test RPC), scoped gateway and immutable hash-pinned release. Use existing verified owner authentication; verify active session and bucket-specific RLS on every delivery. Restrictive policy guards must never grant access to other buckets or change existing application policies. Configure real owner ID through an authorized administrative path, never a public commit. Use only synthetic model assets until a separate review approves live evidence. No service-role keys in browser or repo. Browser-delivered weights can be retained by an authorized device; logout cannot erase downloaded copies.

Preflight: verify free storage and egress limits, project advisors, exact policy names and namespace collisions, approved owner session, deny direct anon/nonowner/download-after-revocation, verify existing questionnaire/worker unchanged, prepare scoped rollback. No hosted deployment is authorized by this note. V110 is a disposable local test, not a migration for production.
