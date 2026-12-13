-- REVIEW CANDIDATE ONLY. Do not apply to hosted project without explicit approval.
-- Create the private bucket using the Storage API, not direct SQL.
-- Owner UUID must be provisioned out-of-band by an authorized administrator.
create schema genesis_prototype_private;
revoke all on schema genesis_prototype_private from public, anon, authenticated;
grant usage on schema genesis_prototype_private to authenticated;
create table genesis_prototype_private.owner_config(singleton boolean primary key default true check(singleton), owner_id uuid not null references auth.users(id));
alter table genesis_prototype_private.owner_config enable row level security;
revoke all on genesis_prototype_private.owner_config from public, anon, authenticated;
create function genesis_prototype_private.session_active() returns boolean
language sql stable security definer set search_path='' as $$
 select exists(select 1 from auth.sessions s join genesis_prototype_private.owner_config o on o.owner_id=s.user_id
 where s.user_id=(select auth.uid()) and s.id::text=(select auth.jwt()->>'session_id'));
$$;
revoke all on function genesis_prototype_private.session_active() from public,anon,authenticated;
grant execute on function genesis_prototype_private.session_active() to authenticated;
create policy genesis_v114_owner_read on storage.objects for select to authenticated
using(bucket_id='genesis-prototype' and (select genesis_prototype_private.session_active()));
create policy genesis_v114_read_guard on storage.objects as restrictive for select to authenticated
using(bucket_id<>'genesis-prototype' or (select genesis_prototype_private.session_active()));
create policy genesis_v114_anon_guard on storage.objects as restrictive for select to anon
using(bucket_id<>'genesis-prototype');
create policy genesis_v114_insert_guard on storage.objects as restrictive for insert to authenticated,anon
with check(bucket_id<>'genesis-prototype');
create policy genesis_v114_update_guard on storage.objects as restrictive for update to authenticated,anon
using(bucket_id<>'genesis-prototype') with check(bucket_id<>'genesis-prototype');
create policy genesis_v114_delete_guard on storage.objects as restrictive for delete to authenticated,anon
using(bucket_id<>'genesis-prototype');
