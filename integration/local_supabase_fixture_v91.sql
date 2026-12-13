-- Disposable local fixture ONLY; never apply to hosted project.
create schema prototype_test_private;
revoke all on schema prototype_test_private from public, anon, authenticated;
create table prototype_test_private.owner_config(id uuid primary key);
alter table prototype_test_private.owner_config enable row level security;
create function public.prototype_test_set_owner(owner_id uuid) returns void
language plpgsql security definer set search_path='' as $$
begin
 insert into prototype_test_private.owner_config values(owner_id);
end $$;
revoke all on function public.prototype_test_set_owner(uuid) from public,anon,authenticated;
grant execute on function public.prototype_test_set_owner(uuid) to service_role;
-- SECURITY DEFINER limited to a boolean about caller's own session; no arbitrary user or session argument.
create function public.prototype_session_active() returns boolean
language sql stable security definer set search_path='' as $$
 select exists(select 1 from auth.sessions s join prototype_test_private.owner_config o on o.id=s.user_id
 where s.user_id=(select auth.uid()) and s.id::text=(select auth.jwt()->>'session_id'));
$$;
revoke all on function public.prototype_session_active() from public,anon;
grant execute on function public.prototype_session_active() to authenticated;
create policy prototype_owner_read on storage.objects for select to authenticated
using(bucket_id='genesis-prototype' and (select public.prototype_session_active()));
