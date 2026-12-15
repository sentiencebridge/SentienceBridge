"""Fresh browser gameplay, baseline input probe and improved route; no direct state mutation."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright,expect
from functools import partial
from pathlib import Path
import sys,json,re,time
root=Path(__file__).parent/'dist'
evidence=Path(__file__).parent/'playtest-v109-evidence';evidence.mkdir(exist_ok=True)
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)));Thread(target=server.serve_forever,daemon=True).start()
notes=[]
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  ctx=b.new_context(viewport={'width':390,'height':844},device_scale_factor=1,has_touch=True)
  page=ctx.new_page();errors=[];external=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
  expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  page.evaluate("()=>navigator.serviceWorker.ready");page.wait_for_function("navigator.serviceWorker.controller!==null",timeout=45000)
  ctx.set_offline(True);page.reload();expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  aim=page.locator('#aim');aim.select_option('auto');aim.focus();aim.press('ArrowDown')
  selected=aim.input_value()
  if '--baseline' in sys.argv:
   notes.append({'baseline_arrow_select':selected,'expected':'north','landmark_guide_count':page.locator('#landmark-bearing').count()})
   print('ASHGROVE_V109_BASELINE '+json.dumps(notes),flush=True)
   assert selected=='auto' and page.locator('#landmark-bearing').count()==0
  else:
   expect(aim).to_have_value('north');aim.select_option('auto')
   notes.append({'fixed_arrow_select':selected})
   page.locator('#class-select').select_option('guardian');page.locator('#class-choose').click();page.locator('[data-talent="0"]').click()
   page.locator('#weapon-select').select_option('spear');page.locator('#weapon-equip').click();expect(page.locator('#weapon-status')).to_have_text('Equipped: spear')
   # A real player-selected combat encounter in the grove, not an arena with reset rewards.
   page.locator('#attack').click();page.locator('#attack').evaluate('(el)=>el.blur()')
   page.keyboard.down(' ')
   try:
    end=time.monotonic()+45
    while time.monotonic()<end:
     status=page.locator('#status').inner_text()
     if 'Undead remaining: 0' in status:break
     hp=int(re.search(r'HP (\d+)',page.locator('#stats').inner_text()).group(1))
     if hp<=65:page.locator('#heal').click();page.locator('#heal').evaluate('(el)=>el.blur()')
     if hp<=35:page.locator('#class-ability').click();page.locator('#class-ability').evaluate('(el)=>el.blur()')
     page.keyboard.press('q');page.wait_for_timeout(300)
     if 'Expedition ended' in status:raise AssertionError('Player fell: '+status)
   finally:page.keyboard.up(' ')
   status=page.locator('#status').inner_text();skills=page.locator('#skills').inner_text()
   assert 'Undead remaining: 6' not in status and 'Expedition ended' not in status,status
   assert re.search(r'melee Lv \d+ \([1-9]\d* XP\)',skills),skills
   notes.append({'combat':status,'skills':skills,'stats':page.locator('#stats').inner_text()})
   page.locator('#view').screenshot(path=str(evidence/'combat.png'))
   def approach():
    page.locator('#walk-mira').click();expect(page.locator('#mira-range')).to_have_text('Mira is within speaking distance.',timeout=35000)
   approach()
   page.locator('[data-conversation="listen"]').click();expect(page.locator('#relationship-status')).to_contain_text('Trust 1')
   page.locator('[data-expedition-choice="scout"]').click();expect(page.locator('#expedition-choice-result')).to_have_text('Expedition accepted.')
   page.locator('#landmark-target').select_option('old_shrine')
   before=page.locator('#landmark-bearing').inner_text()
   page.locator('#walk-landmark').click();expect(page.locator('#landmark-bearing')).to_contain_text('within inspection range',timeout=45000)
   page.locator('#explore').click();expect(page.locator('#explore-journal')).to_contain_text('Old Shrine');expect(page.locator('#explore-status')).to_contain_text('1 / 3')
   notes.append({'route_before':before,'route_arrival':page.locator('#landmark-bearing').inner_text(),'discovery':page.locator('#explore-journal').inner_text()})
   page.locator('#view').screenshot(path=str(evidence/'shrine.png'))
   approach();page.locator('#expedition-choice-claim').click();expect(page.locator('#expedition-choice-result')).to_contain_text('5 gold earned')
   page.locator('[data-conversation="scout"]').click();expect(page.locator('#relationship-status')).to_contain_text('Trust 3')
   page.locator('#mira-free-question').fill('reported discovery scouting');page.locator('#mira-free-ask').click();expect(page.locator('#mira-free-result')).to_contain_text('you reported a discovery')
   expect(page.locator('#mira-memory-source')).to_contain_text('conversation #2 (scout)')
   notes.append({'quest':page.locator('#expedition-choice-result').inner_text(),'relationship':page.locator('#relationship-status').inner_text(),'recall':page.locator('#mira-free-result').inner_text(),'source':page.locator('#mira-memory-source').inner_text(),'stats':page.locator('#stats').inner_text()})
   page.locator('#profile-save').click();expect(page.locator('#profile-result')).to_contain_text('saved on this device')
   page.reload();expect(page.locator('#boss')).to_be_enabled(timeout=45000);page.locator('#profile-resume').click()
   expect(page.locator('#relationship-status')).to_contain_text('Trust 3')
   notes.append({'restore':page.locator('#profile-result').inner_text(),'restored_stats':page.locator('#stats').inner_text(),'relationship':page.locator('#relationship-status').inner_text()})
   print('ASHGROVE_V109_ROUTE_PASS '+json.dumps(notes),flush=True)
  assert not errors,errors;assert not external,external
  b.close()
finally:
 (evidence/('baseline.json' if '--baseline' in sys.argv else 'route.json')).write_text(json.dumps(notes,indent=2))
 server.shutdown()
