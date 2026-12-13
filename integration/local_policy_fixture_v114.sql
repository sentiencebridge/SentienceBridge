-- Disposable local CI only; adversarial broad policies and privileged fixture setup.
create function public.prototype_test_set_owner(owner_id uuid) returns void
language sql security definer set search_path='' as $$
 insert into genesis_prototype_private.owner_config(owner_id) values($1)
$$;
revoke all on function public.prototype_test_set_owner(uuid) from public,anon,authenticated;
grant execute on function public.prototype_test_set_owner(uuid) to service_role;
create policy fixture_broad_read on storage.objects for select to authenticated using(true);
create policy fixture_broad_anon on storage.objects for select to anon using(true);
create policy fixture_broad_insert on storage.objects for insert to authenticated with check(true);
create policy fixture_broad_update on storage.objects for update to authenticated using(true) with check(true);
create policy fixture_broad_delete on storage.objects for delete to authenticated using(true);
