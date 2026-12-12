"""Outcome-free interface memory. Only browser observations, actions and earlier facts enter the method."""
import gzip
import hashlib
import json
import pickle
import re
from pathlib import Path
from urllib.parse import urlsplit

W2 = """You are given a user task and a machine-recorded log of what happened on a website while an agent worked on it. Each step shows the
page, the action and the observed result. Select at most 3 facts about how this website's interface behaves that a newcomer would not
guess and that would save steps or avoid a mistake in a later task on the same website.
Types:
- trap: a step after which the agent could not make progress (nothing changed, an error, a page with no way forward, or leaving the
  website).
- requirement: a step where the site rejected or ignored an action and showed what it needs.
- control: one step where a control did something other than what its name suggests.
Rules: cite only steps from the log. The gloss must describe only what the cited steps show. Do not claim what would happen after the log ends. Do not say whether the task was completed. Do not say which item, forum, user, text or answer to
choose. Skip steps any user would do without thinking. If nothing qualifies, return an empty list. The agent can only act on elements
of the page (click, type into fields, select options, hover, press keys on an element, scroll) and send messages; it cannot use the
browser address bar or type a URL to navigate.
For each fact, list under "entities" every string in the cited steps that names a specific item (a forum, post, user, product, order,
file or search text) rather than a part of the interface, with a one- or two-word kind, so that it can be replaced by a placeholder.
{flag_line}
Answer with JSON only: a list of objects {"type": "trap" | "requirement" | "control", "steps": [...], "entities": [{"text": "...", "kind": "..."}], "gloss": "<when
this matters, at most 25 words>"}. Add "alternative": "<at most 20 words>" only to a trap, and only if a note above says the agent
ran out of actions or left the website; it must name, in single quotes, an element that is visible on the page of the cited step.

Task: {query}
Log:
{transition_log}"""

OUTSIDE = """Note: the episode ended on a page
outside the website."""

LIMIT = """Note: the agent used all 30 allowed actions without finishing."""

HEADING = """Site notes for this page: facts recorded automatically in earlier sessions about how this page's controls behave. They do not say
which item, page or answer your task needs."""

def procedure_calls(action, observation):
    from browsergym.core.action.parsers import NamedArgument, highlevel_action_parser

    nodes = {
        str(node["browsergym_id"]): (node["role"]["value"], node.get("name", {}).get("value", ""))
        for node in observation.get("axtree_object", {}).get("nodes", [])
        if node.get("browsergym_id") is not None and node.get("role", {}).get("value")
    }
    calls = sum(highlevel_action_parser.search_string(action).as_list(), [])
    rendered = []
    for name, args in calls:
        bid_args = {
            "drag_and_drop": ("from_bid", "to_bid"), "click": ("bid",), "dblclick": ("bid",),
            "fill": ("bid",), "select_option": ("bid",), "press": ("bid",), "hover": ("bid",),
            "focus": ("bid",), "clear": ("bid",), "upload_file": ("bid",),
        }.get(name, ())
        parts = []
        for pos, arg in enumerate(args):
            keyword = arg.name if isinstance(arg, NamedArgument) else None
            value = arg.value if keyword else arg
            if keyword in bid_args or (keyword is None and pos < len(bid_args)):
                target = nodes.get(str(value))
                if target:
                    text = target[0] + " " + json.dumps(target[1], ensure_ascii=False)
                else:
                    text = "[element absent from this observation]"
            else:
                text = repr(value)
            parts.append((keyword + "=" if keyword else "") + text)
        rendered.append(f"{name}({', '.join(parts)})")
    return rendered


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_steps(folder):
    paths = sorted(Path(folder).glob('step_*.pkl.gz'),key=lambda p:int(p.name.split('_')[1].split('.')[0]))
    for path in paths:
        with gzip.open(path,'rb') as stream:
            yield pickle.load(stream)


PRIORITY = ['trap','requirement','control']

def path_parts(path):
    return ['{n}' if re.fullmatch(r'[0-9]+',s) else s for s in path.split('/')]

def slot_group(parts):
    return json.dumps([next((s for s in parts if s),''),len(parts)],separators=(',',':'))

def page_key(path,slots):
    parts=path_parts(path)
    for i in slots.get(slot_group(parts),[]):
        parts[i]='{slot}'
    return '/'.join(parts)

def words(text):
    return set(re.findall(r'[^\W_]+',text.casefold(),re.UNICODE))

def display(snapshot, url, query, previous_matches=None):
    key=page_key(urlsplit(url).path or '/',snapshot['slots'])
    matches=[f for f in snapshot['pages'].get(key,[]) if f['type'] in PRIORITY]
    q=words(query)
    ordered=sorted(matches,key=lambda f:(PRIORITY.index(f['type']),-f['count'],-len(q & words(f['text']))))
    eligible=[f for f in ordered if previous_matches is None or previous_matches.get(f['id'],0)<2]
    chosen=eligible[:2]
    text=HEADING+''.join('\n- '+f['text'] for f in chosen) if chosen else ''
    return text,dict(page=key,candidates=[f['id'] for f in ordered],selected=[f['id'] for f in chosen],
                     sources=[f['sources'] for f in chosen],text_sha256=digest(text))

def step_prompt(base,obs,path,step,history=None):
    import os
    snapshot=json.loads(Path(path).read_bytes()) if path else dict(slots={},pages={})
    from collections import Counter
    directory=os.environ.get('RB_REDDIT106_EVIDENCE')
    if history is None and not directory and step:
        raise ValueError('Provide episode match history or a per-episode evidence directory')
    history=history if history is not None else {}
    if directory:
        for i in range(step):
            if i not in history:
                history[i]=json.loads((Path(directory)/'rbv2-display'/f'{i}.json').read_bytes())['candidates']
    matches=Counter(key for i,ids in history.items() if i<step for key in ids)
    text,receipt=display(snapshot,obs['url'],obs['goal'],matches)
    if step in history and history[step]!=receipt['candidates']:
        raise ValueError('Repeated step has inconsistent candidates')
    history[step]=receipt['candidates']
    system=base+'\n\n'+text if text else base
    if directory:
        dest=Path(directory)/'rbv2-display'
        dest.mkdir(exist_ok=True)
        row=dict(**receipt,step=step,system_sha256=digest(system),nm_system_sha256=digest(base))
        target=dest/f'{step}.json'
        raw=json.dumps(row,sort_keys=True).encode()
        if target.exists():
            if target.read_bytes()!=raw:raise ValueError('Inconsistent display step')
        else:
            with target.open('xb') as f:f.write(raw)
    return system

def page(obs):
    from urllib.parse import parse_qsl
    idx=obs['active_page_index']
    if hasattr(idx,'item'):idx=idx.item()
    u=urlsplit(obs['url'])
    path=u.path or '/'
    keys=[k for k,_ in parse_qsl(u.query,keep_blank_values=True)]
    return dict(title=obs['open_pages_titles'][idx][:120],raw_path=path,query_keys=keys,
                path=(path+('?'+'&'.join(keys) if keys else ''))[:80])

def node_role_name(node):
    return node.get('role',{}).get('value',''),node.get('name',{}).get('value','')

def page_signals(obs):
    nodes=obs['axtree_object']['nodes']
    by_id={n['nodeId']:n for n in nodes if 'nodeId' in n}
    def label(n,seen):
        name=node_role_name(n)[1]
        if name:return name
        chunks=[]
        for c in n.get('childIds',[]):
            if c in by_id and c not in seen:
                seen.add(c);chunks.append(label(by_id[c],seen))
        return ' '.join(filter(None,chunks))
    result=[]
    for n in nodes:
        role=node_role_name(n)[0]
        if not n.get('ignored') and role in ('heading','alert','status'):
            name=label(n,set())
            if name and (role,name[:120]) not in result:result.append((role,name[:120]))
    return result

def updated_lines(before,after):
    from collections import Counter
    # Compare exact lines first, including value/expanded/focus changes. Render only role
    # and accessible name. Preserve meaningful alerts before generic changed controls.
    old=Counter(x.strip() for x in before['axtree_txt'].splitlines())
    nodes={str(n['browsergym_id']):node_role_name(n) for n in after['axtree_object']['nodes'] if n.get('browsergym_id') is not None}
    seen=[]
    for line in after['axtree_txt'].splitlines():
        line=line.strip()
        if old[line]:
            old[line]-=1
            continue
        match=re.match(r'(?:\[([^\]]+)\]\s*)?(\w+)(?:\s+(.*))?',line)
        if not match:continue
        bid,role,rest=match.groups()
        if bid in nodes:role,name=nodes[bid]
        else:
            rest=rest or ''
            name_match=re.match(r"""(['"])(.*?)\1(?:\s|$)""",rest)
            name=name_match[2] if name_match else ''
        pair=(role,(role+' '+name).strip()[:120])
        if pair not in seen:seen.append(pair)
    return sorted(seen,key=lambda p:p[0] not in ('alert','status'))[:2]

def site_messages(before,after):
    """Use site feedback exposed in the AX observation, excluding input names and harness text."""
    found=[name for role,name in page_signals(after) if role in ('alert','status') and name.strip()]
    previous={line.strip() for line in before['axtree_txt'].splitlines()}
    for line in after['axtree_txt'].splitlines():
        if line.strip() in previous:
            continue
        m=re.match(r"""^\s*(?:\[[^\]]+\]\s*)?(?:StaticText|alert|status)\s+['"](.*?)['"](?:\s|$)""",line,re.I)
        if m and re.search(r"\b(required field|field is required|please (?:enter|select|choose|fill)|invalid|not valid|must (?:be|contain|match)|cannot be (?:blank|empty))\b",m[1],re.I):
            found.append(m[1][:120])
    return list(dict.fromkeys(found))

def visible_names(obs):
    props=obs.get('extra_element_properties',{})
    names=set()
    for n in obs['axtree_object']['nodes']:
        role,name=node_role_name(n); bid=n.get('browsergym_id')
        if not n.get('ignored') and name and bid is not None and props.get(str(bid),{}).get('visibility',0)>=0.5:
            names.add(name)
    return sorted(names)

def transition_log(steps,site_url):
    """Allowlist observable inputs; retain private AX evidence for deterministic admission only."""
    iterator=iter(steps);before=next(iterator,None)
    if before is None or before.step!=0:raise ValueError('Missing step zero')
    query=before.obs['goal']; home=urlsplit(site_url).hostname
    rows=[];actor_pages=[];trees={};visible={};message=False;no_visibility=0
    for after in iterator:
        if after.step!=before.step+1:raise ValueError('Missing contiguous step')
        a,b=before.obs,after.obs
        action=before.action or (before.agent_info or {}).get('action')
        if not action:raise ValueError('Missing submitted action')
        calls=procedure_calls(action,a)
        if not calls:raise ValueError('Unrenderable action')
        actor_pages.append(page(a)['raw_path'])
        message |= any(c.startswith('send_msg_to_user(') for c in calls)
        calls=[c for c in calls if not c.startswith('send_msg_to_user(')]
        if calls:
            src=page(a);new=page(b);host=urlsplit(b['url']).hostname
            row=dict(step=len(rows)+1,actor_step=before.step,**src,action='; '.join(calls),signal_roles=[])
            if b['last_action_error']:
                kind,result='exception','no confirmed result'
            elif host and host!=home:
                kind,result='outside',f'leaves the website ({host})'
            elif a['axtree_txt']==b['axtree_txt']:
                kind,result='unchanged','nothing changes'
            elif urlsplit(a['url'])[:4]!=urlsplit(b['url'])[:4]:
                signals=page_signals(b)[:2]
                row['signal_roles']=[s[0] for s in signals]
                kind,result='change',f'opens "{new["title"]}" ({new["path"]})'+('; shows: '+'; '.join(s[1] for s in signals) if signals else '')
            else:
                signals=updated_lines(a,b)
                row['signal_roles']=[s[0] for s in signals]
                kind,result='update','the page updates; shows: '+'; '.join(s[1] for s in signals)
            row.update(kind=kind,result=result,after_page=new,
                       signals=signals if kind in ('change','update') else [],
                       site_messages=site_messages(a,b))
            for ob,k in [(a,'before'),(b,'after')]:
                key=digest(ob['axtree_txt']);trees.setdefault(key,ob['axtree_txt']);row[k]=key
            names=visible_names(a);vk=digest(json.dumps(names,ensure_ascii=False));visible.setdefault(vk,names);row['visible']=vk
            no_visibility+=int('extra_element_properties' not in a)
            rows.append(row)
        before=after
    if before.action or (before.agent_info or {}).get('action'):raise ValueError('Missing final post-action observation')
    host=urlsplit(before.obs['url']).hostname
    flag=OUTSIDE if host and host!=home else LIMIT if len(actor_pages)==30 and not message else ''
    return dict(query=query,steps=rows,flag=flag,actor_pages=actor_pages,trees=trees,visible=visible,
                missing_visibility_steps=no_visibility)

def render_line(r):
    return f'On "{r["title"]}" ({r["path"]}): {r["action"]} -> {r["result"]}.'

def extraction_prompt(log):
    data=dict(query=log['query'],flag_line=log['flag'],transition_log='\n'.join(f'[{r["step"]}] {render_line(r)}' for r in log['steps']))
    return re.sub(r'\{(query|flag_line|transition_log)\}',lambda m:data[m[1]],W2)

def parse_items(reply):
    stripped=reply.strip()
    fence=re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",stripped,re.I|re.S)
    val=json.loads(fence[1] if fence else stripped)
    if not isinstance(val,list):raise ValueError('Expected a JSON list')
    return val

def literal_control(rendered):
    """Keep each verb and its literal role/name targets, dropping values, keys and offsets."""
    import io,tokenize
    toks=[t for t in tokenize.generate_tokens(io.StringIO(rendered).readline)
          if t.type not in (tokenize.NEWLINE,tokenize.NL,tokenize.ENDMARKER)]
    calls=[]; verb=None; targets=[]
    for i,t in enumerate(toks):
        if verb is None and t.type==tokenize.NAME:
            verb=t.string
        elif t.string==';':
            calls.append(f"{verb}({', '.join(targets)})");verb=None;targets=[]
        elif t.type==tokenize.NAME and i+1<len(toks) and toks[i+1].type==tokenize.STRING:
            targets.append(t.string+' '+toks[i+1].string)
        elif t.string=='[' and [v.string for v in toks[i:i+6]]==['[','element','absent','from','this','observation']:
            targets.append('[element absent from this observation]')
    if verb:calls.append(f"{verb}({', '.join(targets)})")
    return '; '.join(calls)

def quoted(text):
    return [next(filter(None,q)) for q in re.findall(r'''"([^"\n]+)"|“([^”\n]+)”|(?<!\w)'((?:[^'\n]|(?<=\w)'(?=\w))+)'(?!\w)|‘((?:[^’\n]|(?<=\w)’(?=\w))+)’|`([^`\n]+)`''',text)]

def action_structure(action):
    """Read verbs and literal target roles from the frozen, rendered action grammar."""
    import ast, io, tokenize
    tokens=list(tokenize.generate_tokens(io.StringIO(action).readline))
    calls=[];names=set();absent=False
    for i,t in enumerate(tokens[:-1]):
        if t.type==tokenize.NAME and tokens[i+1].string=='(':
            calls.append(t.string)
        if t.type==tokenize.NAME and t.string in ('button','link') and tokens[i+1].type==tokenize.STRING:
            name=ast.literal_eval(tokens[i+1].string).strip().casefold()
            if len(name)>=4:names.add(name)
        if t.string=='[' and [x.string for x in tokens[i:i+7]]==['[','element','absent','from','this','observation',']']:
            absent=True
    return calls,names,absent


def excluded_action(row):
    calls,_,absent=action_structure(row['action'])
    if absent:return 'target absent from observation'
    if any(v in ('noop','scroll','sleep','pause') or v.startswith('wait') for v in calls):
        return 'noop, scroll or wait action'
    return ''


def log_control_names(rows):
    result=set()
    for row in rows:
        result.update(action_structure(row['action'])[1])
        for role,label in row.get('signals',[]):
            if role in ('button','link'):
                name=label.removeprefix(role+' ').strip().casefold()
                if len(name)>=4:result.add(name)
    return result


LONG_ID=re.compile(r'[a-zA-Z0-9_-]{12,}')


def mask_label_ids(label):
    return LONG_ID.sub('{id}',label)


def qualify(item, rows, flag):
    """Apply the evidence rules to one cited instance."""
    if isinstance(item,dict) and item.get('type')=='route':
        return 'route removed in Revision 4'
    if not isinstance(item,dict) or item.get('type') not in PRIORITY:
        return 'unknown type'
    typ, ids = item['type'], item.get('steps')
    if not isinstance(ids,list) or not ids or any(type(i)!=int or not 1<=i<=len(rows) for i in ids):
        return 'invalid steps'
    if len(ids)!=1:
        return 'single-step instance required'
    cited=[rows[i-1] for i in ids]
    for r in cited:
        why=excluded_action(r)
        if why:return why
    if any(r['kind']=='exception' for r in cited):
        return 'harness exception; no confirmed result'
    row=cited[0]
    if typ=='trap':
        following=rows[ids[0]:ids[0]+2]
        stalled=len(following)==2 and all(r['kind'] in ('unchanged','exception') and not excluded_action(r) for r in following)
        if row['kind'] not in ('unchanged','outside') and not stalled and not (flag and ids[0]>len(rows)-5):
            return 'no trap evidence'
    if typ=='requirement' and not row.get('site_messages'):
        return 'no site alert, status or validation text'
    if typ=='control' and not any(r['kind'] in ('change','update') for r in cited):
        return 'no page change or update'
    return ''


def action_values(action):
    """Return a value-masked rendered action and the original literal values for masking echoes."""
    import ast, io, tokenize
    tokens=list(tokenize.generate_tokens(io.StringIO(action).readline))
    effects=[]; masks={}; depth=0; verb=None; start=0; pos=0
    for i,tok in enumerate(tokens):
        value=tok.string
        if depth==0 and tok.type==tokenize.NAME:
            verb=value
        if tok.type!=tokenize.OP:
            continue
        if depth==1 and value in (',',')'):
            arg=action[start:tok.start[1]]
            key=re.match(r'\s*(\w+)\s*=\s*',arg)
            offset=key.end() if key else len(arg)-len(arg.lstrip())
            name=key[1] if key else None
            if verb in ('fill','type','select_option','press') and (name in ('value','text','options','option','key') or not name and pos==1):
                raw=arg[offset:].strip()
                parsed=ast.literal_eval(raw)
                if verb!='press' or isinstance(parsed,str) and len(parsed)==1 and parsed.isprintable():
                    replacement='{option}' if verb=='select_option' else '{text}'
                    effects.append((start+offset,start+offset+len(raw),repr(replacement)))
                    def collect(v):
                        if isinstance(v,(str,int)) and str(v).strip():
                            for variant in (str(v),json.dumps(str(v),ensure_ascii=False)[1:-1]):
                                masks[variant]=replacement
                        elif isinstance(v,dict):
                            for x in v.values():collect(x)
                        elif isinstance(v,(list,tuple)):
                            for x in v:collect(x)
                    collect(parsed)
            pos+=1
            start=tok.end[1]
        if value in ('(','[','{'):
            if not depth: start=tok.end[1];pos=0
            depth+=1
        elif value in (')',']','}'):
            depth-=1
    for a,b,replacement in reversed(effects):
        action=action[:a]+replacement+action[b:]
    return action,masks


def substitute(text, mapping, boundaries=False):
    """Preserve placeholders when applying literal replacements."""
    if not mapping:return text
    def literal(v):
        pat=re.escape(v)
        if boundaries and v[0].isalnum():pat=r'(?<!\w)'+pat
        if boundaries and v[-1].isalnum():pat+=r'(?!\w)'
        return pat
    pats=[literal(k) for k in sorted(mapping,key=len,reverse=True)]
    pattern=re.compile(r'\{[\w -]+\}|'+ '|'.join(pats))
    return pattern.sub(lambda m:mapping.get(m[0],m[0]) if not m[0].startswith('{') else m[0],text)


def safe_page(page, slots):
    from urllib.parse import unquote
    parts=path_parts(page['raw_path'])
    slot_indices=slots.get(slot_group(parts),[])
    names={unquote(parts[i]) for i in slot_indices if i<len(parts)}
    key=page_key(page['raw_path'],slots)
    safe='/'.join('{id}' if re.fullmatch(r'[A-Za-z0-9_-]{12,}(?:\.[A-Za-z0-9_-]+)?',unquote(p)) else p for p in key.split('/'))
    keys=page.get('query_keys',[])
    return (safe+('?'+'&'.join(keys) if keys else ''))[:80],names


def overlap(text,query):
    view=text.casefold()
    for value in quoted(query):
        if value.strip() and value.casefold() in view:
            return 'quoted source-query string',value
    def sequence(s):return re.findall(r'[^\W_]+',s.casefold())
    tokens=sequence(view);phrases=set(zip(tokens,tokens[1:],tokens[2:]))
    q=sequence(query)
    for phrase in zip(q,q[1:],q[2:]):
        if phrase in phrases:return 'three-word source-query overlap',' '.join(phrase)
    return '',None


def project_fact(plan,slots,*,with_checks=False):
    values=plan['values']
    # Apply the model list, retaining typed-value provenance for overlapping replacements.
    entity={k:values.get(k,v) for k,v in plan['entities'].items()}
    def clean(s):
        return substitute(substitute(s,entity),values,True)
    def page_fields(page):
        path,names=safe_page(page,slots)
        return clean(path),'{name}' if page['title'] in names else mask_label_ids(clean(page['title'])),names
    transitions=[]
    for row in plan['rows']:
        path,title,_=page_fields(row)
        result=row['result']
        if row['kind'] in ('change','update'):
            dest,dest_title,names=page_fields(row['after_page'])
            signals=[]
            for role,signal in row['signals']:
                prefix=role+' ' if row['kind']=='update' and signal.startswith(role+' ') else ''
                name=signal[len(prefix):]
                signals.append(prefix+('{name}' if name in names else mask_label_ids(clean(name))))
            if row['kind']=='change':
                result=f'opens "{dest_title}" ({dest})'+('; shows: '+'; '.join(signals) if signals else '')
            else:
                result='the page updates; shows: '+'; '.join(signals)
        else:
            result=clean(result)
        transitions.append((title,path,clean(row['masked_action']),result))
    title,path,_,_=transitions[0]
    body=f'On "{title}" ({path}): '+'; '.join(a+' -> '+r for _,_,a,r in transitions)+'.'
    results=[r[-1] for r in transitions]
    why,phrase=overlap(body,plan['source_query'])
    body_failure=dict(reason=why,matched=phrase) if why else None
    removed={}
    for field,label in [('gloss',' Note: '),('alternative',' Untested alternative: ')]:
        if field not in plan:
            continue
        annotation=clean(plan[field])
        why,phrase=overlap(annotation,plan['source_query'])
        if why:
            removed[field]=dict(reason=why,matched=phrase)
        else:
            body+=label+annotation
    if with_checks:
        return body,results,body_failure,removed
    return body,results


def render_instance(item,ids,log,slots,episode_values,control_names):
    cited=[log['steps'][i-1] for i in ids];first=cited[0]
    lines='\n'.join(render_line(r) for r in cited)
    trees=[log['trees'][r[k]] for r in cited for k in ('before','after')]
    entities=item.get('entities',[])
    if not isinstance(entities,list):return None,dict(reason='invalid entities list')
    masks={};ignored=[]
    for e in entities:
        if not isinstance(e,dict) or not isinstance(e.get('text'),str) or not isinstance(e.get('kind'),str) or not re.fullmatch(r'[\w-]+(?: [\w-]+)?',e['kind']) or not e['text']:
            ignored.append(e);continue
        value=e['text'];escaped=json.dumps(value,ensure_ascii=False)[1:-1]
        if value not in lines and escaped not in lines:
            ignored.append(e);continue
        for variant in (value,escaped):masks.setdefault(variant,'{'+e['kind']+'}')
    scope='\n'.join(r['action']+' '+r['result'] for r in cited).casefold()
    scope+='\n'+'\n'.join(log_control_names(cited))
    removed={};extra={}
    for field,limit in [('gloss',25),('alternative',20)]:
        if field not in item:continue
        val=item[field]
        if not isinstance(val,str) or not val.strip() or len(val.split())>limit:why='invalid text or word limit'
        elif any(not any(q in tree for tree in trees) for q in quoted(val)):why='quoted string absent from cited AX trees'
        elif field=='gloss' and any(name in val.casefold() and name not in scope for name in control_names):
            why='named link or button absent from cited actions and results'
        elif field=='alternative' and not (item['type']=='trap' and log['flag']):why='alternative requires flagged trap'
        elif field=='alternative' and not any(q in log['visible'][first['visible']] for q in re.findall(r"(?<!\w)'([^'\n]+)'(?!\w)",val)):why='no quoted visible element'
        else:why=''
        if why:removed[field]=why
        else:extra[field]=val.strip()
    rows=[]
    for r in cited:
        fields=('title','raw_path','query_keys','kind','result','after_page','signals')
        rows.append(dict(**{k:r[k] for k in fields},masked_action=action_values(r['action'])[0]))
    plan=dict(rows=rows,type=item['type'],entities=masks,values=episode_values,source_query=log['query'],**extra)
    text,results,body_failure,annotation_failures=project_fact(plan,slots,with_checks=True)
    for field,failure in annotation_failures.items():
        removed[field]=failure['reason']
        del plan[field]
    info=dict(removed_fields=removed,ignored_entities=ignored)
    if annotation_failures:
        info['annotation_matches']={field:f['matched'] for field,f in annotation_failures.items()}
    if body_failure:
        return None,dict(**info,**body_failure,rendered=text)
    control=literal_control(first['action'])
    fact=dict(type=item['type'],raw_path=first['raw_path'],control=substitute(control,masks),
              literal_control=control,result=results,result_type=[r['kind'] for r in cited],
              text=text,steps=ids,render_plan=plan,render_slots=slots)
    fact['id']=digest(json.dumps([fact['type'],ids,text,control],sort_keys=True,ensure_ascii=False))
    return fact,info


def admit(items,log,slots=None):
    rows=log['steps'];slots=slots or {};facts=[];decisions=[]
    values={};control_names=log_control_names(rows)
    for r in rows:values.update(action_values(r['action'])[1])
    for pos,item in enumerate(items):
        if isinstance(item,dict) and item.get('type')=='route':
            decisions.append(dict(status='dropped',reason='route removed in Revision 4',instances=[]))
            continue
        if pos>=3 or not isinstance(item,dict) or item.get('type') not in PRIORITY:
            reason='exceeds three proposals' if pos>=3 else 'unknown type'
            decisions.append(dict(status='dropped',reason=reason,instances=[]));continue
        ids=item.get('steps')
        groups=[[i] for i in ids] if isinstance(ids,list) and ids else [ids]
        tried=[];chosen=None
        for group in groups:
            rec=dict(steps=group)
            reason=qualify(dict(item,steps=group),rows,log['flag'])
            if reason:
                tried.append(dict(**rec,status='dropped',reason=reason));continue
            fact,detail=render_instance(item,group,log,slots,values,control_names)
            if fact is None:
                tried.append(dict(**rec,status='dropped',**detail));continue
            if chosen is None:
                chosen=(fact,detail)
                tried.append(dict(**rec,status='admitted',**detail))
            else:
                tried.append(dict(**rec,status='later eligible instance',**detail))
        if chosen:
            fact,detail=chosen
            facts.append(fact)
            decisions.append(dict(status='admitted',id=fact['id'],instances=tried,**detail))
        else:
            reasons=list(dict.fromkeys(a['reason'] for a in tried))
            decisions.append(dict(status='dropped',instances=tried,reason=reasons[0] if len(reasons)==1 else 'all instances rejected (multiple reasons)'))
    return facts,decisions

def learned_slots(sources):
    """Reindex all earlier observations when a fifth segment value generalizes a page key."""
    from collections import defaultdict
    values=defaultdict(lambda:defaultdict(set))
    for s in sources:
        for path in s['paths']:
            parts=path_parts(path);group=slot_group(parts)
            for i,v in enumerate(parts):
                if v:values[group][i].add(v)
    slots={g:[i for i,vs in positions.items() if len(vs)>=5] for g,positions in values.items()}
    return {g:sorted(v) for g,v in slots.items() if v}


def snapshot(sources,slots=None):
    from collections import defaultdict
    if slots is None:slots=learned_slots(sources)
    identities={};outcomes=defaultdict(set);reindexed_drops=[]
    for s in sources:
        for f in s['facts']:
            if f['type'] not in PRIORITY:
                continue
            key=page_key(f['raw_path'],slots)
            literal=(key,f['literal_control'])
            text,result=f['text'],f['result']
            if 'render_plan' in f:
                render_slots={**f['render_slots'],**{g:sorted(set(ix)|set(f['render_slots'].get(g,[]))) for g,ix in slots.items()}}
                text,result,body_failure,_=project_fact(f['render_plan'],render_slots,with_checks=True)
                if body_failure:
                    reindexed_drops.append(dict(task=s['task_id'],fact=f['id'],**body_failure))
                    continue
            outcomes[literal].add(f['result_type'][0])
            identity=(key,f['literal_control'],tuple(result))
            if identity not in identities:
                identities[identity]=dict(id=digest(json.dumps(identity,ensure_ascii=False)),type=f['type'],text=text,count=0,sources=[],literals=set(),page=key)
            entry=identities[identity]
            if s['task_id'] not in entry['sources']:
                entry['sources'].append(s['task_id'])
                entry['count']+=1
            entry['literals'].add(literal)
    conflicts={k for k,v in outcomes.items() if len(v)>1}
    pages=defaultdict(list)
    for f in identities.values():
        if not conflicts.intersection(f.pop('literals')):pages[f['page']].append(f)
    return dict(slots=slots,pages=dict(pages),reindexed_drops=reindexed_drops,conflicts=[dict(page=k[0],control=k[1],result_types=sorted(outcomes[k])) for k in sorted(conflicts)])

def store(task_id,log,facts):
    return dict(task_id=task_id,paths=[r['raw_path'] for r in log['steps']],facts=facts)


def extract(log):
    """Run W2 with the frozen prompt and bounded retries."""
    import os
    from types import SimpleNamespace
    from utils.deepseek_transport import DeepSeekTransport
    from utils.reddit106_judge_retry import InvalidJudgeOutput, JudgeRetriesExhausted, judge_call
    from utils.reddit106_evidence import record

    try:
        from journal_judge import bounded
    except ModuleNotFoundError as error:
        if error.name != "journal_judge":
            raise
        bounded = None

    def evaluate(frozen):
        config = SimpleNamespace(system_instruction=None, temperature=1.0, max_output_tokens=None)
        try:
            reply = DeepSeekTransport("extractor").generate_content(
                model="deepseek-flash", contents=frozen["prompt"], config=config
            ).text
            record("rbv2_reply", role="extractor", answer=reply)
            items = parse_items(reply)
        except (ValueError, RuntimeError) as error:
            raise InvalidJudgeOutput("Invalid W2 reply") from error
        return dict(answer=reply, value=items)

    payload = dict(prompt=extraction_prompt(log))
    root = Path(os.environ["RB_REDDIT106_EVIDENCE"])
    try:
        if bounded is None:
            root.mkdir(parents=True, exist_ok=True)
            return judge_call("extractor", payload, evaluate)
        return bounded(root / "extractor-call", "extractor", payload, evaluate)
    except JudgeRetriesExhausted:
        return dict(answer=None, value=[], exhausted=True)
