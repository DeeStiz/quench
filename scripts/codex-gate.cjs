#!/usr/bin/env node
// Maintainer-only helper: check the Codex connector's review for one PR revision.
// No checkout, merges or approvals. External contributors should ignore this script
// and follow CONTRIBUTING.md — it hardcodes the DeeStiz GitHub account.
// A copy of the owner's ~/.local/bin/codex-pr-review for cloud sessions, which
// do not have it. Usage and exit codes are the same (0 complete or reconciled,
// 2 findings or open threads, 3 missing/pending/failed, 1 error):
//   node scripts/codex-gate.cjs wait|status DeeStiz/quench PR FULL_HEAD_SHA
//   node scripts/codex-gate.cjs reconcile DeeStiz/quench PR FULL_HEAD_SHA ROOT_ID...
// It needs gh signed in as DeeStiz. Merge only after status exits 0 on the head
// you are merging. See ~/.local/share/codex-pr-review/README.md on the Mac.
'use strict';
const {execFileSync} = require('node:child_process');
const {setTimeout:sleep} = require('node:timers/promises');
const {mkdirSync,writeFileSync,unlinkSync,existsSync,statSync} = require('node:fs');
const {homedir} = require('node:os');
const gh = process.env.GH_BIN || 'gh';
const bot = u => u?.id === 199175422 && u.login === 'chatgpt-codex-connector[bot]' && u.type === 'Bot';
const marker = sha => '<!-- codex-review-request:' + sha + ' -->';
const api = (...args) => JSON.parse(execFileSync(gh,['api','--hostname','github.com',...args],
  {encoding:'utf8',stdio:['ignore','pipe','pipe'],maxBuffer:32*1024*1024,timeout:30000,env:{...process.env,GH_PROMPT_DISABLED:'1'}}));
function all(path) { return api(path+'?per_page=100','--paginate','--slurp').flat(); }
function summaryFor(comments, sha) {
  const own = comments.filter(c=>bot(c.user) && c.body.includes('<!-- codex-pull-request-review-summary -->'))
    .sort((a,b)=> Date.parse(b.updated_at)-Date.parse(a.updated_at));
  for(const c of own) {
    const match = c.body.match(/<!-- codex-review-state:v1 (.+?) -->/);
    if (!match) return {result:'unknown'};
    const data = JSON.parse(match[1]);
    const code = data.code_review;
    if (code?.commit_sha !== sha) continue;
    const security=data.security_review?.commit_sha===sha ? data.security_review : null;
    const outcome=result=>({result,code,security,updated:c.updated_at,id:c.id});
    const checks = [code];
    if (security) checks.push(security);
    if (checks.some(r=>['failed','cancelled','canceled','skipped','error'].includes(r.status))) return outcome('failed');
    if (checks.some(r=>r.status!=='completed')) return outcome('pending');
    if (checks.some(r=>typeof r.has_unresolved_findings!=='boolean')) return outcome('unknown');
    if (checks.some(r=>r.has_unresolved_findings)) return outcome('findings');
    return outcome('complete');
  }
  if (comments.some(c=> c.user.login === 'DeeStiz' && c.body.includes(marker(sha)))) return {result:'requested'};
  return {result:'missing'};
}
function state(comments,sha) {return summaryFor(comments,sha).result;}
function validate(repo, num, sha) {
  if (!/^DeeStiz\/[A-Za-z0-9_.-]+$/.test(repo) || ['.','..'].includes(repo.split('/')[1]) ||
      !/^[1-9]\d*$/.test(num) || !/^[a-f0-9]{40}$/.test(sha)) throw Error('Expected DeeStiz/REPO NUMBER FULL_HEAD_SHA');
}
function getPR(repo,num,sha,open) {
  const pr = api('repos/'+repo+'/pulls/'+num);
  if (pr.base.repo.full_name !== repo || pr.head.sha !== sha) throw Error('Repository or PR head changed. Check the latest diff.');
  if (open && (pr.state!=='open' || pr.draft)) throw Error('PR is closed or in draft.');
  return pr;
}
function check(repo,num,sha,open=true) {
  validate(repo,num,sha);
  const pr = getPR(repo,num,sha,open);
  const comments = all('repos/'+repo+'/issues/'+num+'/comments');
  const summary=summaryFor(comments,sha);
  return {result:summary.result,summary,pr,comments};
}
function request(repo,num,sha) {
  validate(repo,num,sha);
  const dir=homedir()+'/.local/state/codex-pr-review';
  mkdirSync(dir,{recursive:true,mode:0o700});
  const lock=dir+'/'+repo.split('/')[1]+'-'+num+'-'+sha+'.lock';
  if (existsSync(lock) && Date.now()-statSync(lock).mtimeMs>600000) unlinkSync(lock);
  try {writeFileSync(lock,'',{flag:'wx',mode:0o600});} catch(e) {if (e.code==='EEXIST') return; throw e;}
  try {
    const {pr,result,comments}=check(repo,num,sha);
    if (result!=='missing') return result;
    if (api('user').login!=='DeeStiz') throw Error('Unexpected GitHub account');
    const reactions=all('repos/'+repo+'/issues/'+num+'/reactions');
    if (reactions.some(r=>bot(r.user) && r.content==='eyes')) return 'active';
    if (comments.some(c=>/^@codex review\b/i.test(c.body.trim()) && Date.now()-Date.parse(c.created_at)<120000)) return 'active';
    getPR(repo,num,sha,true);
    const res=api('repos/'+repo+'/issues/'+num+'/comments','--method','POST','-f','body=@codex review\n\n'+marker(sha));
    console.log('Requested Codex review',res.html_url);
    return 'requested';
  } finally {unlinkSync(lock);}
}
// GitHub's versioned summary and its mutable review threads are independent.
const query=`query($name:String!, $num:Int!, $after:String) {
  repository(owner:"DeeStiz",name:$name) {
    pullRequest(number:$num) {
      headRefOid baseRefName
      reviewThreads(first:100,after:$after) {
        totalCount pageInfo { hasNextPage endCursor }
        nodes {
          isResolved isOutdated resolvedBy { login }
          comments(first:1) { nodes { databaseId originalCommit { oid } } }
        }
      }
    }
  }
}`;
function threads(repo,num,sha) {
  const rows=new Map(), cursors=new Set();
  let after, count;
  do {
    const {data,errors}=api('graphql','-f','query='+query,'-f','name='+repo.split('/')[1],
      '-F','num='+num,...(after?['-f','after='+after]:[]));
    const pr=data?.repository?.pullRequest;
    if(errors?.length || pr?.headRefOid!==sha || pr.baseRefName!=='main')
      throw Error('Cannot verify GitHub review threads on this main PR and head.');
    const {nodes,pageInfo,totalCount}=pr.reviewThreads;
    count??=totalCount;
    if(count!==totalCount || typeof pageInfo?.hasNextPage!=='boolean') throw Error('Review thread inventory changed or incomplete.');
    for(const t of nodes) {
      const root=t.comments.nodes[0], id=root?.databaseId;
      if(!Number.isSafeInteger(id) || rows.has(id) || typeof t.isResolved!=='boolean' || typeof t.isOutdated!=='boolean')
        throw Error('Incomplete or duplicate GitHub review thread.');
      rows.set(id,{resolved:t.isResolved,outdated:t.isOutdated,by:t.resolvedBy?.login,original:root.originalCommit?.oid});
    }
    after=pageInfo.hasNextPage && pageInfo.endCursor;
    if(pageInfo.hasNextPage && (!after || cursors.has(after))) throw Error('Invalid review thread cursor.');
    cursors.add(after);
  } while(after);
  if(rows.size!==count) throw Error('Incomplete review thread inventory.');
  return rows;
}

function evaluate(summary,rows,notes,sha,ids) {
  const roots=notes.filter(n=>n.in_reply_to_id==null);
  if(roots.length!==rows.size || new Set(roots.map(n=>n.id)).size!==rows.size || roots.some(n=>!rows.has(n.id)))
    throw Error('GitHub comments and review threads differ. Refresh before merging.');
  const current=roots.filter(n=>bot(n.user) && n.original_commit_id===sha);
  const open=roots.filter(n=>!rows.get(n.id).resolved);
  const evidence=[];
  for(const n of current) {
    const t=rows.get(n.id);
    const reply=notes.find(r=>r.in_reply_to_id===n.id && r.user?.login==='DeeStiz' &&
      r.user.id===81448767 && r.original_commit_id===sha && r.body?.trim());
    if(t.resolved && !t.outdated && t.original===sha && n.commit_id===sha && t.by==='DeeStiz' && reply)
      evidence.push({id:String(n.id),reply});
  }
  const details={current,open,evidence};
  const hold=reason=>({...details,result:'findings',reason});
  if(open.length) return hold('Inspect open review threads, including older revisions.');
  if(summary.result==='complete') return {...details,result:'complete'};
  if(summary.security?.has_unresolved_findings) return hold('Security findings require a clean security review.');
  if(roots.some(n=>bot(n.user) && (!n.original_commit_id || n.original_commit_id!==rows.get(n.id).original)))
    return hold('Cannot verify the original commit for every Codex root.');
  if(summary.code?.has_any_findings!==true || !current.length || current.length!==evidence.length)
    return hold('Cannot account for the flagged summary with owner replies and resolutions on this exact commit.');
  const expected=evidence.map(e=>e.id).sort();
  if(!ids || ids.length!==expected.length || [...ids].sort().some((id,i)=>id!==expected[i]))
    return hold('Summary still flags code findings. Inspect the full review and replies. Only after independently verifying every disposition, use reconcile with root IDs '+expected.join(' ')+'.');
  return {...details,result:'reconciled',reason:'Code summary still flags findings. All specified threads have owner replies and resolutions on this SHA. Dispositions confirmed by caller.'};
}

function inspect(repo,num,sha,open,ids) {
  const first=check(repo,num,sha,open);
  if(first.pr.base.ref!=='main') throw Error('PR base changed. Expected main.');
  if(!['complete','findings'].includes(first.result)) return first;
  const notes=all('repos/'+repo+'/pulls/'+num+'/comments');
  const rows=threads(repo,num,sha);
  const verdict=evaluate(first.summary,rows,notes,sha,ids);
  const last=check(repo,num,sha,open);
  if(last.pr.base.ref!=='main' || JSON.stringify(first.summary)!==JSON.stringify(last.summary))
    throw Error('Review changed during inspection. Recheck before merging.');
  return {pr:last.pr,rows,...verdict};
}

async function main() {
  const [mode,repo,num,sha,...ids]=process.argv.slice(2);
  if (!['status','wait','reconcile'].includes(mode) ||
      (mode==='reconcile' ? !ids.length || ids.some(id=>!/^\d+$/.test(id)) : ids.length))
    throw Error('Usage: codex-pr-review status|wait|reconcile DeeStiz/REPO NUMBER FULL_HEAD_SHA [ROOT_ID ...]');
  const start=Date.now();
  let previous='';
  let attempted=false;
  do {
    const report=inspect(repo,num,sha,mode!=='status',mode==='reconcile'?ids:null);
    const {pr,result}=report;
    if (previous!==result) console.log(pr.html_url,sha,result);
    previous=result;
    if (report.rows) {
      console.log('GitHub threads:',report.rows.size,'open:',report.open.length,'Codex roots on this SHA:',report.current.length);
      for(const n of new Set([...report.current,...report.open])) {
        const t=report.rows.get(n.id);
        console.log(t.resolved?'resolved':'open',t.outdated?'outdated':'current',n.html_url,JSON.stringify(n.path),JSON.stringify(n.body.slice(0,340)));
      }
      for(const {id,reply} of report.evidence) console.log('Owner reply for',id,reply.html_url,JSON.stringify(reply.body.slice(0,340)));
      if(report.reason) console.log(report.reason);
      if(result==='findings') process.exitCode=2;
      return;
    }
    if (mode!=='wait'||result==='failed'||result==='unknown') { process.exitCode=3; return; }
    if (result==='missing' && !attempted && Date.now()-start>=75000) {
      const action=request(repo,num,sha);
      attempted=!!action && action!=='active';
    }
    await sleep(15000);
  } while (Date.now()-start<1200000);
  throw Error('No verified completion after 20 minutes. Inspect Codex settings and the PR before merging.');
}
module.exports={inspect,evaluate,summaryFor,state,validate,check,request,api,all};
if (require.main===module) main().catch(e=>{console.error(e.message.split('\n')[0]); process.exitCode=1;});
