-- Disposable local experiment only; never a production migration.
begin;
create schema genesis_session_fixture;
revoke all on schema genesis_session_fixture from public;
grant usage on schema genesis_session_fixture to authenticated;
create function genesis_session_fixture.active_owner_session() returns boolean
language sql stable security definer set search_path = ''
as $$
 select auth.uid() is not null and exists (
   select 1 from auth.sessions s
   where s.user_id = auth.uid() and s.id::text = auth.jwt()->>'session_id'
   and (s.not_after is null or s.not_after > now())
 );
$$;
revoke all on function genesis_session_fixture.active_owner_session() from public;
grant execute on function genesis_session_fixture.active_owner_session() to authenticated;
create policy genesis_fixture_active_session on storage.objects as restrictive for select to authenticated
 using (bucket_id <> 'genesis-private-models' or (select genesis_session_fixture.active_owner_session()));
commit;
