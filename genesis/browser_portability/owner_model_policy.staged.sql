-- STAGING TEMPLATE ONLY. Execute with psql -v owner_uuid=<verified immutable auth user UUID>
-- on a separately approved target, after reviewing its storage policies.
-- Provision private bucket with Storage API, not by inserting metadata rows.
-- No client writes; restrictive policies protect even against other permissive rules.
begin;
create policy genesis_owner_model_read on storage.objects
  for select to authenticated
  using (bucket_id = 'genesis-private-models'
    and (select auth.uid()) = :'owner_uuid'::uuid
    and name in ('v1/genesis.onnx','v1/tokenizer.json','v1/manifest.json'));
create policy genesis_model_read_guard on storage.objects as restrictive
  for select to anon, authenticated
  using (bucket_id <> 'genesis-private-models' or (
    (select auth.uid()) = :'owner_uuid'::uuid
    and name in ('v1/genesis.onnx','v1/tokenizer.json','v1/manifest.json')));
create policy genesis_model_insert_guard on storage.objects as restrictive
  for insert to anon, authenticated
  with check (bucket_id <> 'genesis-private-models');
create policy genesis_model_update_guard on storage.objects as restrictive
  for update to anon, authenticated
  using (bucket_id <> 'genesis-private-models')
  with check (bucket_id <> 'genesis-private-models');
create policy genesis_model_delete_guard on storage.objects as restrictive
  for delete to anon, authenticated
  using (bucket_id <> 'genesis-private-models');
commit;
