\set ON_ERROR_STOP on
-- Local disposable PostgreSQL only; fake IDs and storage rows.
create role anon nologin;
create role authenticated nologin;
create schema auth;
create schema storage;
create function auth.uid() returns uuid language sql stable as $$
 select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid
$$;
create table storage.objects(bucket_id text not null,name text not null, primary key(bucket_id,name));
alter table storage.objects enable row level security;
grant usage on schema auth,storage to anon,authenticated;
grant select,insert,update,delete on storage.objects to anon,authenticated;
insert into storage.objects values
 ('genesis-private-models','v1/genesis.onnx'),('genesis-private-models','v1/tokenizer.json'),
 ('genesis-private-models','v1/manifest.json'),('genesis-private-models','v2/unapproved.onnx'),
 ('other-bucket','keep.txt');
\set owner_uuid 11111111-1111-4111-8111-111111111111
\ir owner_model_policy.staged.sql
-- Deliberately overbroad preexisting policy to verify restrictive guard.
create policy broad_fixture on storage.objects for all to anon,authenticated using(true) with check(true);
set role anon;
do $$ begin
 if (select count(*) from storage.objects where bucket_id='genesis-private-models')<>0 then raise exception 'anonymous read leak'; end if;
 if (select count(*) from storage.objects where bucket_id='other-bucket')<>1 then raise exception 'unrelated bucket changed'; end if;
 begin insert into storage.objects values ('genesis-private-models','anon.txt'); raise exception 'anonymous insert permitted'; exception when insufficient_privilege then null; end;
end $$;
reset role;
set role authenticated;
select set_config('request.jwt.claim.sub','22222222-2222-4222-8222-222222222222',false);
do $$ begin
 if (select count(*) from storage.objects where bucket_id='genesis-private-models')<>0 then raise exception 'nonowner read leak'; end if;
end $$;
select set_config('request.jwt.claim.sub','11111111-1111-4111-8111-111111111111',false);
do $$ declare n int; begin
 if (select count(*) from storage.objects where bucket_id='genesis-private-models')<>3 then raise exception 'owner allowlist incorrect'; end if;
 begin insert into storage.objects values ('genesis-private-models','v1/new.onnx'); raise exception 'owner insert permitted'; exception when insufficient_privilege then null; end;
 update storage.objects set name='changed.onnx' where bucket_id='genesis-private-models';get diagnostics n=row_count;
 if n<>0 then raise exception 'owner update permitted'; end if;
 delete from storage.objects where bucket_id='genesis-private-models';get diagnostics n=row_count;
 if n<>0 then raise exception 'owner delete permitted'; end if;
 begin update storage.objects set bucket_id='genesis-private-models' where bucket_id='other-bucket'; raise exception 'cross-bucket move permitted'; exception when insufficient_privilege then null; end;
 update storage.objects set name='other.txt' where bucket_id='other-bucket';get diagnostics n=row_count;
 if n<>1 then raise exception 'unrelated bucket update blocked'; end if;
end $$;
reset role;
select 'PASS: owner allowlist, anonymous/nonowner denial, all writes denied, unrelated bucket preserved' as outcome;
