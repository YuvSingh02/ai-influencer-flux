import csv, json, re
rows=[x for x in csv.DictReader(open('/home/claude/ai-influencer-flux/dataset/candidates_2026-12-12/selection.csv')) if x['status']=='keep']
SHOT={'waist-up photo':'waist-up photo','thigh-up photo':'thigh-up photo','close-up photo':'close-up photo','full-body photo':'full-body photo'}
def conv(c):
    p=[s.strip() for s in c.split(',')][1:]
    q=[]
    for s in p:
        if q and q[-1].startswith('wearing') and not s.startswith(('in ','on ','at ','by ','plain')): q[-1]+=', '+s
        else: q.append(s)
    p=q
    p=[s for s in p if s!='head to feet']
    shot=p.pop(0)
    orient='facing the camera'; head=None; cam='eye-level'; expr=None; pose=[]; wear=None; bg=None
    for s in p:
        if s in('facing the camera',): orient='facing the camera'
        elif s=='three-quarter view': orient='three-quarter view'
        elif s=='three-quarter view from behind': orient='back three-quarter view'
        elif s=='side profile view': orient='side profile'
        elif s=='seen from behind': orient='back view'
        elif 'camera angle' in s: cam=s.replace(' camera angle',' angle')
        elif s.endswith('expression') or s in('happy',):
            if s=='happy': continue
            expr=s.replace(' expression','').replace('big laugh','laughing')
            if expr in('neutral','sad','surprised','angry'): expr+=' expression'
        elif s.startswith('wearing'): wear=s
        elif s.startswith(('in ','on ','at ','by ','plain')): bg=s
        else: pose.append(s)
    ps=' '.join(pose)
    if 'looking back over her shoulder' in ps: head='looking back over her shoulder'; pose=[x for x in pose if 'shoulder' not in x]
    elif orient=='back view': head='head facing away'; expr=None
    elif orient=='side profile': head='looking forward'
    elif 'mirror selfie' in ps: head='looking at the phone in the mirror'
    elif orient=='three-quarter view' and 'selfie' not in ps: head='looking toward the camera'
    else: head='looking at the camera'
    if 'from above' in ps: cam='high angle'
    pose=', '.join(pose) or 'standing'
    if bg.startswith('plain'):
        bg=bg.replace('plain ','seamless ')+' background'; light='soft diffused studio lighting'
    else:
        light={'night':'evening city lighting','dusk':'dusk ambient lighting'}
        light=next((v for k,v in light.items() if k in bg),'natural ambient lighting')
        bg=re.sub(r'^(in|on|at|by) (an? |the )?','',bg)+' background'
    wear=wear.replace('t-shirt','T-shirt')
    out=['zmira',shot,orient,head,cam]+([expr] if expr else [])+[pose,wear,bg,light]
    return ', '.join(out)+'.'
M=[]
for r in rows:
    src=r['source']; g=r['group']
    M.append(dict(id=r['image'].rsplit('.',1)[0], status='keep', group=g, source=src,
      origin_hf={'v2':'yuvraj1205/mira-lora:v2/dataset_v2','v3':'yuvraj1205/mira-lora:v3/dataset_v3','bank12':'yuvraj1205/mira-flux-lora:bank/mira/validation'}[src.split('/')[0]]+'/'+src.split('/')[1],
      face_sface=float(r['face']) if r['face'] not in('','None') else None, caption=conv(r['caption']), caption_old=r['caption'],
      seed=None, settings={'v2':'approved v2 dataset (Z-Image Turbo + mira_v2 LoRA; per-image seeds not recorded)','v3':'v3 dataset (Z-Image Turbo + mira_v2 LoRA; seeds in v3 run logs)','bank12':'Bank12 validation run 2026-12-12, bank/bank12.py (seed in filename)'}[src.split('/')[0]],
      caption_check='auto-converted from eye-checked labels; lighting/background inferred from setting' if src.startswith(('v2','v3')) else 'auto-converted from eye-checked labels'))
    if src.startswith('bank12'): M[-1]['seed']=int(src.split('_s')[1][:4])
Z='Z-Image Turbo bf16 + mira_v2 1.0 + REALSTAGRAM_ZIMG 0.4, 8 steps, cfg 1, face_detail v2 1.0 denoise 0.5'
W='seamless white studio background, soft diffused lighting.'
G='seamless grey studio background, soft diffused lighting.'
new={
'P1_side_2102':('gap_pilot','05_s1051',0.8,'full-body photo, side profile facing frame right, looking forward, eye-level, neutral expression, standing with arms at her sides, wearing a fitted white T-shirt, slate-blue leggings and white sneakers, '+W,'guide outfit copied; SFace unreliable on profile'),
'P3_low_2104':('gap_pilot','07_s1070',0.8,'full-body photo, facing the camera, looking at the camera, low angle, neutral expression, standing with feet apart, wearing a fitted white T-shirt, teal-blue trousers and cream sneakers, '+W,''),
'P4_high_2101':('gap_pilot','08_s1080',0.8,'full-body photo, facing the camera, looking up at the camera, high angle, neutral expression, standing, wearing a fitted white T-shirt, navy leggings and white sneakers, '+W,''),
'P5_angry_2102':('gap_pilot',None,1.0,'waist-up photo, facing the camera, looking at the camera, eye-level, angry expression, arms crossed, wearing a fitted beige T-shirt and black jeans, '+W,'HOLD: owner full-res review pending'),
'P6_walk_2104':('gap_pilot',None,1.0,'full-body photo, three-quarter view, looking ahead, eye-level, soft smile, walking mid-stride barefoot, wearing a charcoal athletic tank top and black leggings, '+W,'barefoot'),
'G01_2204':('gap21',None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, neutral expression, standing relaxed, wearing a fitted black T-shirt, grey leggings and white sneakers, '+W,'requested walking; came out standing'),
'G03_2201':('gap21',None,1.0,'full-body photo, three-quarter view facing frame left, looking forward, eye-level, neutral expression, walking mid-stride, wearing a fitted white T-shirt, black leggings and white sneakers, '+G,'requested side profile; came out three-quarter'),
'G04_2203':('gap21','07_s1070',0.8,'full-body photo, facing the camera, looking at the camera, low angle, neutral expression, standing with feet apart, wearing a fitted white T-shirt, blue jeans and white sneakers, '+W,'guide outfit copied'),
'G05_2202':('gap21',None,1.0,'full-body photo, back three-quarter view, looking back over her shoulder, eye-level, soft smile, standing, wearing a fitted navy T-shirt, black leggings and white sneakers, '+W,''),
'G06_2201':('gap21',None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, happy smile, sitting cross-legged on a white studio block, wearing a fitted olive T-shirt, blue jeans and white sneakers, '+W,'requested three-quarter; came out front'),
'G07_2201':('gap21',None,1.0,'full-body photo, three-quarter view, looking toward the camera, eye-level, neutral expression, sitting on a white chair, wearing a fitted grey T-shirt, black leggings and white sneakers, '+G,'requested right profile; came out three-quarter'),
'G08_2204':('gap21',None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, laughing, sitting cross-legged on the floor, wearing a black tank top, grey leggings and white sneakers, '+W,''),
'G09_2201':('gap21',None,1.0,'full-body photo, back view, head facing away, eye-level, standing, wearing a fitted dark grey T-shirt, blue jeans and white sneakers, '+W,'no face; 4 seeds near-identical'),
'G10_2204':('gap21',None,1.0,'full-body photo, back three-quarter view, looking back over her shoulder, eye-level, neutral expression, standing, wearing a fitted beige T-shirt, black leggings and white sneakers, '+G,''),
'G14_2201':('gap21','08_s1080',0.8,'full-body photo, facing the camera, looking down, high angle, neutral expression, standing, wearing a fitted white T-shirt, blue jeans and white sneakers, '+W,'requested three-quarter + looking up; came out front, eyes down'),
'G15_2204':('gap21','05_s1051',0.8,'full-body photo, side profile facing frame left, looking forward, eye-level, neutral expression, standing with arms at her sides, wearing a fitted white T-shirt, blue jeans and white sneakers, '+W,'requested arms crossed; arms down. SFace unreliable on profile'),
'G16_2203':('gap21',None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, slightly sad expression, standing with arms at her sides, wearing a fitted grey T-shirt, navy leggings and white sneakers, '+W,'sad weak; requested three-quarter, came out front'),
'G17_2204':('gap21',None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, surprised expression, standing with arms at her sides, wearing a fitted pink T-shirt, blue jeans and white sneakers, '+G,''),
'G20_2201':('gap21',None,1.0,'thigh-up photo, three-quarter view, looking at the camera, eye-level, laughing, standing, wearing a fitted white athletic tank top and black leggings, '+W,''),
'G21_2204':('gap21',None,1.0,'thigh-up photo, side profile facing frame left, looking toward the camera, eye-level, neutral expression, standing, wearing a fitted black T-shirt and blue jeans, '+G,'head turned toward camera, not pure profile'),
'G23_2204':('gap21','07_s1070 crop top 0.62',0.8,'thigh-up photo, facing the camera, looking at the camera, low angle, neutral expression, standing, wearing a fitted white T-shirt and blue jeans, seamless light grey studio background, soft diffused lighting.','same guide/outfit as G04 -> same group'),
'G25_2201':('gap21',None,1.0,'waist-up photo, three-quarter view, looking at the camera, eye-level, neutral expression, standing, wearing a fitted navy T-shirt, '+G,'requested sad, eyes down; came out neutral'),
'G26_2202':('gap21','05_s1051 crop top 0.30',0.8,'close-up photo, side profile facing frame left, looking forward, eye-level, neutral expression, head and shoulders, wearing a fitted white T-shirt, '+W,''),
'G27_2203':('gap21',None,1.0,'close-up photo, facing the camera, looking at the camera, eye-level, surprised expression, head and shoulders, wearing a fitted black T-shirt, '+W,'requested three-quarter; came out front'),
}
for k,(run,guide,dn,cap,note) in new.items():
    M.append(dict(id=k, status='hold' if k.startswith('P5') else 'keep', group=run, source=f'{run}/{k}.png',
      origin_hf=f'yuvraj1205/mira-flux-lora:dataset/{run}_2026-12-13/{k}.png', face_sface=None, caption='zmira, '+cap, seed=int(k[-4:]),
      settings={'recipe':Z,'mode':'img2img Bank12 guide (mira3.wf_refine)' if guide else 'txt2img prompt-only (mira3.wf_photo)','guide':guide,'denoise':dn,'prompt':'see gap21.json / pilot.json on HF'},
      caption_check='written by eye from 1024px view', note=note))

W2='seamless white studio background, soft diffused lighting.'
LG='seamless light grey studio background, soft diffused lighting.'
gap3={
'A02_2304':('05_s1051 mirrored',0.88,'full-body photo, side profile, looking forward, eye-level, neutral expression, standing with arms at her sides, wearing a fitted white T-shirt, grey leggings and white sneakers, '+W2,'guide top colour copied; 0.88 freed leggings colour'),
'A03_2301':('05_s1051 crop top 0.62',0.80,'thigh-up photo, side profile, looking forward, eye-level, neutral expression, standing, wearing a fitted white T-shirt and black leggings, '+W2,'guide top copied'),
'A04_2305':('06_s1060',0.88,'full-body photo, back view, head facing away, eye-level, standing, wearing a fitted white T-shirt, charcoal leggings and white sneakers, '+W2,'0.88 freed leggings; top still guide white'),
'A06_2304':('04_s1041',0.88,'full-body photo, three-quarter view, looking at the camera, eye-level, neutral expression, standing, wearing a fitted beige T-shirt, black jeans and white sneakers, '+LG,'0.88: outfit fully as prompted'),
'A07_2305':('04_s1041 mirrored',0.88,'full-body photo, three-quarter view, looking at the camera, eye-level, neutral expression, standing, wearing a fitted white T-shirt, grey leggings and white sneakers, '+W2,'mirrored guide gives opposite three-quarter'),
'A08_2304':(None,1.0,'full-body photo, facing the camera, looking up at the camera, high angle, neutral expression, standing, wearing a fitted dusty pink T-shirt, blue jeans and white sneakers, '+W2,'requested three-quarter; came out front high angle'),
'E01_2305':(None,1.0,'close-up photo, facing the camera, looking at the camera, eye-level, angry expression, head and shoulders, wearing a fitted black T-shirt, '+G,''),
'E02_2302':(None,1.0,'waist-up photo, facing the camera, looking at the camera, eye-level, angry expression, arms crossed, wearing a fitted olive T-shirt, '+W2,'requested three-quarter; came out front'),
'E03_2303':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, angry expression, standing with arms crossed, wearing a fitted grey T-shirt, navy leggings and white sneakers, '+W2,''),
'E04_2303':(None,1.0,'close-up photo, facing the camera, looking at the camera, eye-level, sad expression with teary eyes, head and shoulders, wearing a fitted grey T-shirt, '+W2,''),
'E05_2301':(None,1.0,'waist-up photo, facing the camera, looking down, eye-level, sad expression, standing, wearing a fitted beige T-shirt, '+G,'requested three-quarter; came out front'),
'E06_2304':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, sad expression, sitting on the floor hugging her knees, wearing a fitted navy T-shirt, black leggings and white sneakers, '+W2,''),
'E07_2303':(None,1.0,'waist-up photo, facing the camera, looking at the camera, eye-level, surprised expression, both hands on her cheeks, wearing a fitted white athletic tank top, '+G,''),
'E08_2303':(None,1.0,'close-up photo, three-quarter view, looking toward the camera, eye-level, laughing, head and shoulders, wearing a fitted dusty pink T-shirt, '+W2,''),
'E09_2304':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, happy smile, walking toward the camera, wearing an olive athletic tank top, black leggings and white sneakers, '+G,''),
'E10_2303':(None,1.0,'waist-up photo, facing the camera, looking at the camera, eye-level, surprised expression, standing, wearing a fitted black T-shirt and blue jeans, '+W2,'requested thigh-up; framed waist-up'),
'P01_2303':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, soft smile, sitting on a white stool with hands clasped, wearing a fitted grey T-shirt, black jeans and white sneakers, '+G,''),
'P03_2301':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, soft smile, kneeling and sitting back on her heels, wearing a fitted white T-shirt and grey leggings, '+G,''),
'P04_2304':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, neutral expression, standing with hands in her pockets, wearing a fitted olive T-shirt, blue jeans and white sneakers, '+W2,''),
'P05_2301':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, neutral expression, stretching both arms overhead, wearing a charcoal athletic tank top, black leggings and white sneakers, '+G,'requested three-quarter; came out front'),
'P06_2305':(None,1.0,'full-body photo, facing the camera, looking at the camera, eye-level, soft smile, sitting cross-legged on the floor, wearing a fitted beige T-shirt, navy leggings and white sneakers, '+W2,'requested legs to one side; came out cross-legged'),
}
for k,(guide,dn,cap,note) in gap3.items():
    M.append(dict(id=k, status='keep', group='gap3', source=f'gap3/{k}.png',
      origin_hf=f'yuvraj1205/mira-flux-lora:dataset/gap3_2026-12-13/{k}.png', face_sface=None, caption='zmira, '+cap, seed=int(k[-4:]),
      settings={'recipe':Z,'mode':'img2img Bank12 guide (mira3.wf_refine)' if guide else 'txt2img prompt-only (mira3.wf_photo)','guide':guide,'denoise':dn,'prompt':'see gap3.json on HF'},
      caption_check='written by eye from 1024px view', note=note))

GR='seamless grey studio background, soft diffused lighting.'
gap4={
'B02_2403':('gap21/G09_2201',0.88,'full-body photo, back view, head facing away, eye-level, standing, wearing a white racerback athletic tank top, black leggings and white sneakers, '+LG,''),
'B03_2404':('gap21/G10_2204',0.88,'full-body photo, back three-quarter view, looking back over her shoulder, eye-level, neutral expression, standing, wearing a fitted olive T-shirt, blue jeans and white sneakers, '+GR,''),
'B04_2405':('gap21/G05_2202 mirrored',0.88,'full-body photo, back three-quarter view, looking back over her shoulder, eye-level, neutral expression, standing, wearing a fitted dark grey T-shirt, black leggings and white sneakers, '+W2,''),
'H02_2406':(None,1.0,'full-body photo, facing the camera, looking up at the camera, high angle, laughing, standing, wearing a fitted grey T-shirt, navy leggings and white sneakers, '+GR,''),
'H03_2404':(None,1.0,'waist-up photo, facing the camera, looking up at the camera, high angle, happy smile, standing, wearing a fitted olive T-shirt, '+W2,''),
'H04_2403':('gap3/A08_2304',0.88,'full-body photo, facing the camera, looking up at the camera, high angle, sad expression, standing, wearing a fitted beige T-shirt, blue jeans and white sneakers, '+W2,'same guide layout as A08 -> same group'),
'L03_2401':('gap21/G23_2204',0.88,'thigh-up photo, facing the camera, looking at the camera, low angle, neutral expression, standing, wearing a fitted olive T-shirt and black jeans, '+LG,'same guide layout as G23 -> same group'),
'S02_2403':('gap3/A02_2304 mirrored',0.88,'full-body photo, side profile, looking forward, eye-level, neutral expression, standing, wearing a fitted beige T-shirt, black leggings and white sneakers, '+W2,''),
'T02_2401':('gap3/A06_2304 mirrored',0.88,'full-body photo, three-quarter view, looking at the camera, eye-level, soft smile, standing, wearing a fitted pink T-shirt, black jeans and white sneakers, '+GR,''),
}
for k,(guide,dn,cap,note) in gap4.items():
    M.append(dict(id=k, status='keep', group='gap4', source=f'gap4/{k}.png',
      origin_hf=f'yuvraj1205/mira-flux-lora:dataset/gap4_2026-12-13/{k}.png', face_sface=None, caption='zmira, '+cap, seed=int(k[-4:]),
      settings={'recipe':Z,'mode':'img2img own-dataset guide (mira3.wf_refine)' if guide else 'txt2img prompt-only (mira3.wf_photo)','guide':guide,'denoise':dn,'prompt':'see gap4.json on HF'},
      caption_check='written by eye from 1024px view', note=note))

# --- owner review 2026-12-13
REJECT={'P01_2303':'owner reject','E10_2303':'owner reject','E03_2303':'owner reject','P5_angry_2102':'owner reject'}
HOLD={'E04_2303','E01_2305'}
REJECTED=[dict(id=m['id'],source=m['source'],reason=REJECT[m['id']]) for m in M if m['id'] in REJECT]
M=[m for m in M if m['id'] not in REJECT]
for m in M:
    if m['id'] in HOLD: m['status']='hold'; m['note']=(m.get('note','')+'; owner hold for review').strip('; ')
    if m['id']=='A04_2305': m['caption']=m['caption'].replace('full-body photo','head-to-ankle photo'); m['note']+='; feet cropped at the shoes (owner framing fix)'

# --- individual inspection 2026-12-13 (face / eyes / hands / anatomy pages, bench inspect p01-p27)
INSPECT_REJECT={'G07_2201':'eye colour drift: light green-grey eyes (Mira: brown/hazel)',
 'G08_2204':'text artefact: "ZMIR" printed on the sneaker sole',
 'S02_2403':'eye colour drift: blue-grey eyes; head turned to camera, not a profile'}
REJECTED+=[dict(id=m['id'],source=m['source'],reason=INSPECT_REJECT[m['id']]) for m in M if m['id'] in INSPECT_REJECT]
M=[m for m in M if m['id'] not in INSPECT_REJECT]
CAPFIX={'G01_2204':('neutral expression','annoyed expression'),
 'G21_2204':('side profile facing frame left, looking toward the camera','three-quarter view, looking at the camera'),
 'E05_2301':('waist-up photo, facing the camera','waist-up photo, three-quarter view'),
 'P05_2301':('eye-level, neutral expression, stretching','eye-level, soft smile, stretching'),
 'G25_2201':('looking at the camera, eye-level, neutral expression','looking down, eye-level, slightly sad expression')}
for m in M:
    if m['id'] in CAPFIX:
        a,b=CAPFIX[m['id']]; assert a in m['caption'],m['id']; m['caption']=m['caption'].replace(a,b); m['note']=(m.get('note','')+'; caption corrected on inspection').strip('; ')

# --- owner review round 2 (2026-12-13)
OWNER2={'E01_2305':'owner reject (round 2)','E04_2303':'owner reject (round 2)','T02_2401':'owner reject (round 2)'}
REJECTED+=[dict(id=m['id'],source=m['source'],reason=OWNER2[m['id']]) for m in M if m['id'] in OWNER2]
M=[m for m in M if m['id'] not in OWNER2]
for m in M:
    if m['id']=='G27_2203':
        a='close-up photo, facing the camera, looking at the camera'; assert a in m['caption']
        m['caption']=m['caption'].replace(a,'close-up photo, three-quarter view, looking off to the side'); m['note']=(m.get('note','')+'; head orientation corrected (owner)').strip('; ')
# hair length, checked by eye on hair sheets h01-h09 (actual visible length)
LONG={'v2_016','v2_022','v2_058','v2_062','v2_123','v2_132','v2_156','v2_168','v2_172','v2_178','v2_181'}
BOB={'v2_069','v2_070','v2_073','v2_080','v2_083','v2_092','v2_104','v2_162','v2_163','v3_d102','v3_l035','v3_d024','v3_d034','v3_d094'}
SHOULDER={'v2_001','v2_007','v2_011','v2_025','v2_052','v2_064','v2_072','v2_095','v2_097','v2_100','v2_106','v2_112','v2_121','v2_130','v2_140','v2_144','v2_145','v2_151','v2_157','v2_192','v3_d051','v3_d070','v3_d112'}
for m in M:
    key=m['id'].split('__')[-1]
    hair='long straight hair past her shoulders' if key in LONG else 'shoulder-length straight hair' if key in SHOULDER else 'a chin-length bob'
    if m['source'].split('/')[0] in ('v2','v3'): assert key in LONG|BOB|SHOULDER, key
    m['hair']=hair; m['caption']=m['caption'].replace(', wearing ', f', with {hair}, wearing ',1)

# --- near-duplicate removal (layout >= 0.90 screen, dataset/manifest/neardup.json; decided by eye 2026-12-13)
NEARDUP={'G14_2201':'near-dup of P4_high_2101 (layout 0.970, colour 0.942)',
 'G15_2204':'near-dup of bank12 05 (layout 0.971, same white tee/jeans profile)',
 'P1_side_2102':'near-dup of bank12 05 (layout 0.982)',
 'A04_2305':'near-dup of bank12 06 back view (layout 0.961)',
 'G04_2203':'near-dup of P3_low_2104 (layout 0.948); copies pose-ref 07',
 'B03_2404':'near-dup of G10_2204 (layout 0.925, colour 0.973)',
 'D_bank12_eye__bank12_04_s1041':'near-dup of A06_2304 (layout 0.912); A06 keeps the angle with a new outfit'}
REJECTED+=[dict(id=m['id'],source=m['source'],reason=NEARDUP[m['id']]) for m in M if m['id'] in NEARDUP]
M=[m for m in M if m['id'] not in NEARDUP]

# --- groups (union-find): same v2 outfit session, v3 studio session, Bank12 session, near-dup / guide-lineage pairs
par={m['id']:m['id'] for m in M}
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
def u(a,b):
    if a in par and b in par: par[f(a)]=f(b)
import re as _re
by={}
for m in M:
    if m['source'].startswith('v2'): key='v2:'+_re.search(r'wearing (.+?), [^,]+ background',m['caption']).group(1)
    elif m['source'].startswith('v3') and 'studio' in m['caption']: key='v3studio'
    elif m['source'].startswith('bank12'): key='bank12'
    else: key=None
    if key: by.setdefault(key,[]).append(m['id'])
for ids in by.values():
    for x in ids[1:]: u(ids[0],x)
# guide lineage: every generated image -> its guide (including removed / unpicked intermediates). Root guides that are
# Bank12 session images (01-12, incl. pose refs 07/08) all map to the Bank12 session family.
PARENT={'P1_side_2102':'bank12','P3_low_2104':'bank12','P4_high_2101':'bank12',
 'G04_2203':'bank12','G11':'bank12','G14_2201':'bank12','G15_2204':'bank12','G23_2204':'bank12','G24':'bank12','G26_2202':'bank12',
 'A02_2304':'bank12','A03_2301':'bank12','A04_2305':'bank12','A05':'bank12','A06_2304':'bank12','A07_2305':'bank12',
 'B01':'A04_2305','B02_2403':'G09_2201','B03_2404':'G10_2204','B04_2405':'G05_2202','T01':'A06_2304','T02_2401':'A06_2304','T03':'A07_2305','T04':'A06_2304',
 'S01':'A02_2304','S02_2403':'A02_2304','L01':'bank12','L02':'P3_low_2104','L03_2401':'G23_2204','H04_2403':'A08_2304'}
def root(x):
    while x in PARENT: x=PARENT[x]
    return x
fam={}
for m in M:
    r='bank12' if m['source'].startswith('bank12') else root(m['id'])
    fam.setdefault(r,[]).append(m['id'])
for ids in fam.values():
    for x in ids[1:]: u(ids[0],x)
u('B_v3_pass__v3_d070','E_v3_borderline_3q__v3_d024')   # remaining near-dup pair outside a family
gid={}
for m in M:
    r=f(m['id']); gid.setdefault(r,'g%03d'%(len(gid)+1)); m['group_id']=gid[r]

# --- validation: 12 categories, one independent group each (all members of the group go to val)
VAL={'front':'G01_2204','three-quarter':'G03_2201','side':'A_core_v2__v2_062','back':'G10_2204','high':'H02_2406',
     'close-up':'A_core_v2__v2_025','full body':'P05_2301','happy':'E09_2304','sad':'E05_2301','surprised':'G17_2204'}
vg={next(m['group_id'] for m in M if m['id']==v):cat for cat,v in VAL.items()}
for m in M:
    m['split']='val' if m['group_id'] in vg else 'train'
    if m['split']=='val': m['val_category']=vg[m['group_id']]

json.dump(REJECTED,open('/home/claude/work/rejected.json','w'),indent=1)
json.dump(M,open('/home/claude/work/manifest.json','w'),indent=1)
print(len(M))
for m in M[:3]+M[40:46]+M[48:50]: print(m['caption'])
