import { useEffect, useMemo, useRef, useState } from 'react'

const MINUTES_PER_DAY = 1440
const DAY_WORK_START = 480   // 08:00
const DAY_WORK_END = 1200    // 20:00
const DAY_WORK_SPAN = DAY_WORK_END - DAY_WORK_START // 720 min per day

function fmtTime(t) {
  const d = Math.floor(t / MINUTES_PER_DAY) + 1
  const m = t % MINUTES_PER_DAY
  const hh = String(Math.floor(m / 60)).padStart(2, '0')
  const mm = String(m % 60).padStart(2, '0')
  return `D${d} ${hh}:${mm}`
}

function toAbsoluteMin(day, hhmm) {
  const d = Math.max(1, Math.min(5, Number(day) || 1))
  const [hhStr, mmStr] = String(hhmm || '08:00').split(':')
  const hh = Math.max(0, Math.min(23, Number(hhStr) || 0))
  const mm = Math.max(0, Math.min(59, Number(mmStr) || 0))
  return (d - 1) * MINUTES_PER_DAY + hh * 60 + mm
}

function toWorkPct(t, numDays) {
  const d = Math.floor(t / MINUTES_PER_DAY)
  const offset = t % MINUTES_PER_DAY
  const clamped = Math.max(DAY_WORK_START, Math.min(DAY_WORK_END, offset))
  const workMins = d * DAY_WORK_SPAN + (clamped - DAY_WORK_START)
  return Math.max(0, Math.min(100, (workMins * 100) / (numDays * DAY_WORK_SPAN)))
}

function SteelCard({ title, badge, active = false, className = '', children, onClick }) {
  return (
    <div
      onClick={onClick}
      className={`steel-card ${active ? 'steel-card-active' : ''} ${className}`}
      style={onClick ? { cursor: 'pointer' } : undefined}
    >
      <span className="screw screw-tl" />
      <span className="screw screw-tr" />
      <span className="screw screw-bl" />
      <span className="screw screw-br" />
      {title && (
        <>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <h3 style={{
              margin: 0,
              fontSize: 14,
              fontWeight: 800,
              letterSpacing: '0.09em',
              textTransform: 'uppercase',
              color: 'var(--bronze-glow)',
            }}>
              {title}
            </h3>
            {badge}
          </div>
          <div className="rust-seam" />
        </>
      )}
      {children}
    </div>
  )
}

export default function App() {
  const [state, setState] = useState(null)
  const [runData, setRunData] = useState(null)
  const [previewPlanId, setPreviewPlanId] = useState(null)
  const [mode, setMode] = useState('rule')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [ganttDays, setGanttDays] = useState(3)

  // Custom event state (Day + HH:MM)
  const [customType, setCustomType] = useState('machine_breakdown')
  const [customMachine, setCustomMachine] = useState('M1')
  const [bdStartDay, setBdStartDay] = useState(2)
  const [bdStartTime, setBdStartTime] = useState('08:00')
  const [bdEndDay, setBdEndDay] = useState(2)
  const [bdEndTime, setBdEndTime] = useState('20:00')
  const [rushArrDay, setRushArrDay] = useState(1)
  const [rushArrTime, setRushArrTime] = useState('12:00')
  const [rushDueDay, setRushDueDay] = useState(2)
  const [rushDueTime, setRushDueTime] = useState('16:00')
  const [rushDuration, setRushDuration] = useState(120)

  // Incident Intake state
  const [intakeMessage, setIntakeMessage] = useState('')
  const [intakeCurrentDay, setIntakeCurrentDay] = useState(1)
  const [intakeBusy, setIntakeBusy] = useState(false)
  const [intakeResult, setIntakeResult] = useState(null)
  const [draftMachine, setDraftMachine] = useState('')
  const [draftDay, setDraftDay] = useState('')
  const [draftStartTime, setDraftStartTime] = useState('')
  const [draftEndTime, setDraftEndTime] = useState('')
  const intakeReqRef = useRef({ seq: 0, message: '', currentDay: 1 })

  function clearIntakeDraft() {
    setIntakeResult(null)
    setDraftMachine('')
    setDraftDay('')
    setDraftStartTime('')
    setDraftEndTime('')
  }

  async function fetchState() {
    try {
      const res = await fetch('/api/state')
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      setState(data)
      if (data.active_run && !data.active_run.approved) {
        setRunData(data.active_run)
        const rec = data.active_run.coordinator_choice?.recommended_plan_id
        setPreviewPlanId(rec || data.active_run.pareto_plans?.[0]?.plan_id || null)
      } else {
        setRunData(null)
        setPreviewPlanId(null)
      }
    } catch (e) {
      setError(`Backend unreachable: ${e.message}`)
    }
  }

  useEffect(() => {
    fetchState()
  }, [])

  async function triggerDisrupt(payload) {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await fetch('/api/disrupt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setRunData(data)
      const rec = data.coordinator_choice?.recommended_plan_id
      setPreviewPlanId(rec || data.pareto_plans?.[0]?.plan_id || null)
      setNotice(`Recovery completed in ${data.elapsed_seconds}s (${data.overall_mode})`)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleParseIncident(e) {
    e.preventDefault()
    if (!intakeMessage.trim()) {
      clearIntakeDraft()
      setError('Enter an incident message in English, Hindi, or Hinglish.')
      return
    }
    if (intakeMessage.length > 1000) {
      clearIntakeDraft()
      setError('Incident message must be 1000 characters or fewer.')
      return
    }
    const sentMsg = intakeMessage
    const sentDay = Number(intakeCurrentDay)
    const seq = ++intakeReqRef.current.seq
    intakeReqRef.current.message = sentMsg
    intakeReqRef.current.currentDay = sentDay

    clearIntakeDraft()
    setIntakeBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await fetch('/api/parse-incident', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: sentMsg,
          current_day: sentDay,
        }),
      })
      const data = await res.json()
      if (
        intakeReqRef.current.seq !== seq ||
        intakeReqRef.current.message !== sentMsg ||
        intakeReqRef.current.currentDay !== sentDay
      ) {
        return
      }
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setIntakeResult(data)
      if (data.draft && data.draft.is_machine_breakdown === true) {
        setDraftMachine(data.draft.machine_id || '')
        setDraftDay(data.draft.day != null ? String(data.draft.day) : '')
        setDraftStartTime(data.draft.start_time || '')
        setDraftEndTime(data.draft.end_time || '')
      } else if (!data.llm_available) {
        setCustomType('machine_breakdown')
      }
    } catch (err) {
      if (
        intakeReqRef.current.seq === seq &&
        intakeReqRef.current.message === sentMsg &&
        intakeReqRef.current.currentDay === sentDay
      ) {
        clearIntakeDraft()
        setError(err.message)
      }
    } finally {
      if (intakeReqRef.current.seq === seq) {
        setIntakeBusy(false)
      }
    }
  }

  function handleConfirmDraft(e) {
    e.preventDefault()
    if (intakeBusy || busy) return
    if (!draftMachine || !draftDay || !draftStartTime || !draftEndTime) {
      setError('All draft fields (machine, day, start time, end time) must be filled before confirming.')
      return
    }
    const startMin = dayTimeToMinutes(Number(draftDay), draftStartTime)
    const endMin = dayTimeToMinutes(Number(draftDay), draftEndTime)
    if (endMin <= startMin) {
      setError('Draft end time must be strictly after start time.')
      return
    }
    triggerDisrupt({
      event: {
        type: 'machine_breakdown',
        machine_id: draftMachine,
        start: startMin,
        end: endMin,
      },
      mode,
    })
  }

  async function handleCustomDisrupt(e) {
    e.preventDefault()
    if (customType === 'machine_breakdown') {
      await triggerDisrupt({
        mode,
        event: {
          type: 'machine_breakdown',
          machine_id: customMachine,
          start: toAbsoluteMin(bdStartDay, bdStartTime),
          end: toAbsoluteMin(bdEndDay, bdEndTime),
        },
      })
    } else {
      const uid = String(Date.now()).slice(-4)
      await triggerDisrupt({
        mode,
        event: {
          type: 'rush_order',
          arrival: toAbsoluteMin(rushArrDay, rushArrTime),
          order: {
            id: `ORD-RUSH-${uid}`,
            product: 'Custom Forged Part',
            due_time: toAbsoluteMin(rushDueDay, rushDueTime),
            priority: 1,
            late_penalty_per_hour: 5000,
            material_requirements: [{ material_id: 'MAT-STEEL', quantity: 3 }],
            operations: [
              {
                id: `OP-RUSH-${uid}-A`,
                required_capability: 'CNC',
                required_skill: 'CNC',
                duration: Number(rushDuration),
              },
            ],
          },
        },
      })
    }
  }

  async function handleApprove(planId) {
    if (!runData) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await fetch('/api/approve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: runData.run_id, plan_id: planId }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setState(data)
      // Clear preview and disable old approve buttons
      setPreviewPlanId(null)
      setRunData((prev) => (prev ? { ...prev, approved: true } : null))
      setNotice(`Plan ${planId} approved and committed (state v${data.state_version}).`)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleReset() {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await fetch('/api/reset', { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setState(data)
      setRunData(null)
      setPreviewPlanId(null)
      setNotice(`Factory reset to clean baseline schedule (state v${data.state_version}).`)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const previewPlan = useMemo(() => {
    if (!runData || !previewPlanId) return null
    return runData.pareto_plans.find((p) => p.plan_id === previewPlanId) || null
  }, [runData, previewPlanId])

  const displayedAssignments = previewPlan
    ? previewPlan.schedule.assignments
    : state?.active_schedule?.assignments || []

  const displayedDowntime = runData?.context?.machine_downtime || state?.committed_downtime || {}

  const changedSet = useMemo(() => new Set(previewPlan?.changed_op_ids || []), [previewPlan])
  const rushSet = useMemo(() => new Set(previewPlan?.new_rush_op_ids || []), [previewPlan])
  const frozenSet = useMemo(
    () => new Set((runData?.context?.frozen_assignments || []).map((a) => a.operation_id)),
    [runData],
  )

  if (!state) {
    return (
      <div className="container">
        <SteelCard title="REFORGE // INITIALIZING FORGE CONSOLE">
          <p style={{ color: 'var(--text-muted)' }}>
            {error || 'Connecting to deterministic recovery engine...'}
          </p>
        </SteelCard>
      </div>
    )
  }

  const { factory, metrics, utilisation, scenarios, approval_history } = state
  const approvalDisabled =
    busy || !runData || runData.approved || runData.state_version !== state.state_version

  const proposalLogTitle =
    runData?.overall_mode === 'RULE_BASED'
      ? 'Rule-Based Proposals'
      : 'Multi-Agent Critique & Proposals'

  return (
    <div className="container">
      {/* Header Forge Bar */}
      <SteelCard title={null}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 16 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
              <span style={{
                fontSize: 28,
                fontWeight: 900,
                letterSpacing: '0.14em',
                color: 'var(--bronze-glow)',
                textShadow: '0 2px 6px rgba(0,0,0,0.85)',
              }}>
                REFORGE
              </span>
              <span className="badge badge-steel">STATE v{state.state_version}</span>
              {approval_history.length > 0 && (
                <span className="badge badge-bronze">{approval_history.length} COMMITTED</span>
              )}
            </div>
            <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 4 }}>
              Multi-Agent Factory Disruption Recovery &amp; Human-in-the-Loop Approval Console
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', gap: 6, background: '#121316', padding: 4, borderRadius: 7, border: '1px solid #443424' }}>
              <button
                type="button"
                className={mode === 'rule' ? 'btn-bronze' : 'btn-steel'}
                onClick={() => setMode('rule')}
                style={{ padding: '6px 12px' }}
              >
                Rule Mode
              </button>
              <button
                type="button"
                className={mode === 'live' ? 'btn-bronze' : 'btn-steel'}
                onClick={() => setMode('live')}
                style={{ padding: '6px 12px' }}
              >
                Live LLM
              </button>
            </div>
            <button type="button" className="btn-rust" onClick={handleReset} disabled={busy}>
              Reset Baseline
            </button>
          </div>
        </div>
      </SteelCard>

      {(error || notice) && (
        <div style={{ marginTop: 14 }}>
          {error && (
            <div style={{
              padding: '10px 14px',
              borderRadius: 6,
              background: 'rgba(122, 44, 18, 0.45)',
              border: '1px solid var(--rust-bright)',
              color: '#ffd0b8',
              fontSize: 13,
            }}>
              <strong>FAULT:</strong> {error}
            </div>
          )}
          {notice && (
            <div style={{
              padding: '10px 14px',
              borderRadius: 6,
              background: 'rgba(168, 107, 45, 0.2)',
              border: '1px solid var(--bronze-mid)',
              color: 'var(--bronze-glow)',
              fontSize: 13,
            }}>
              {notice}
            </div>
          )}
        </div>
      )}

      {/* KPI Plates */}
      <div className="grid-4" style={{ marginTop: 18 }}>
        <SteelCard title="On-Time Orders" badge={<span className="badge badge-bronze">ACTIVE</span>}>
          <div className="mono" style={{ fontSize: 34, fontWeight: 800, color: 'var(--text-primary)' }}>
            {metrics.complete_ontime_orders} <span style={{ fontSize: 16, color: 'var(--text-dim)' }}>/ {factory.orders.length}</span>
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 6 }}>
            Unscheduled ops: {metrics.unscheduled_op_count}
          </div>
        </SteelCard>

        <SteelCard title="Late Penalty" badge={<span className={`badge ${metrics.late_order_count > 0 ? 'badge-rust' : 'badge-bronze'}`}>{metrics.late_order_count} LATE</span>}>
          <div className="mono" style={{ fontSize: 34, fontWeight: 800, color: metrics.late_order_count > 0 ? 'var(--rust-ember)' : 'var(--bronze-glow)' }}>
            ₹{metrics.total_late_penalty.toLocaleString()}
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 6 }}>
            Total late minutes: {metrics.total_late_minutes}
          </div>
        </SteelCard>

        <SteelCard title="Overtime Cost" badge={<span className="badge badge-steel">{metrics.total_overtime_minutes} MIN</span>}>
          <div className="mono" style={{ fontSize: 34, fontWeight: 800, color: 'var(--text-primary)' }}>
            ₹{metrics.total_overtime_cost.toLocaleString()}
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 6 }}>
            Prorated/min, rounded once/worker
          </div>
        </SteelCard>

        <SteelCard title="Days 1-3 Utilisation" badge={<span className="badge badge-steel">REG HOURS</span>}>
          <div className="mono" style={{ fontSize: 34, fontWeight: 800, color: 'var(--bronze-glow)' }}>
            {utilisation.days_1_3_pct}%
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 6 }}>
            {utilisation.days_1_3_busy_minutes} / {utilisation.days_1_3_capacity_minutes} machine-min
          </div>
        </SteelCard>
      </div>

      {/* Main Workspace: Gantt + Disruption Injector */}
      <div className="grid-2" style={{ marginTop: 18 }}>
        {/* Machine Timeline / Gantt */}
        <SteelCard
          title={previewPlan ? `Schedule Preview // ${previewPlan.plan_id}` : `Active Factory Schedule (Days 1-${ganttDays})`}
          badge={
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <button
                type="button"
                className={ganttDays === 3 ? 'btn-bronze' : 'btn-steel'}
                onClick={() => setGanttDays(3)}
                style={{ padding: '4px 10px', fontSize: 11 }}
              >
                Days 1-3
              </button>
              <button
                type="button"
                className={ganttDays === 5 ? 'btn-bronze' : 'btn-steel'}
                onClick={() => setGanttDays(5)}
                style={{ padding: '4px 10px', fontSize: 11 }}
              >
                All 5 Days
              </button>
              {previewPlan ? (
                <span className="badge badge-bronze">{previewPlan.source}</span>
              ) : (
                <span className="badge badge-steel">COMMITTED</span>
              )}
            </div>
          }
        >
          {/* Before vs After comparison banner during preview */}
          {previewPlan && (
            <div style={{
              marginBottom: 12,
              padding: '8px 12px',
              borderRadius: 6,
              background: '#131518',
              border: '1px solid var(--bronze-mid)',
              display: 'grid',
              gridTemplateColumns: 'repeat(4, 1fr)',
              gap: 8,
              fontSize: 12,
            }}>
              <div>
                <div style={{ color: 'var(--text-dim)', fontSize: 10 }}>LATE ORDERS</div>
                <div className="mono">{metrics.late_order_count} → <strong style={{ color: 'var(--bronze-glow)' }}>{previewPlan.late_orders}</strong></div>
              </div>
              <div>
                <div style={{ color: 'var(--text-dim)', fontSize: 10 }}>LATE PENALTY</div>
                <div className="mono">₹{metrics.total_late_penalty.toLocaleString()} → <strong style={{ color: 'var(--bronze-glow)' }}>₹{previewPlan.late_penalty.toLocaleString()}</strong></div>
              </div>
              <div>
                <div style={{ color: 'var(--text-dim)', fontSize: 10 }}>OVERTIME COST</div>
                <div className="mono">₹{metrics.total_overtime_cost.toLocaleString()} → <strong style={{ color: 'var(--bronze-glow)' }}>₹{previewPlan.overtime_cost.toLocaleString()}</strong></div>
              </div>
              <div>
                <div style={{ color: 'var(--text-dim)', fontSize: 10 }}>CHANGED OPS</div>
                <div className="mono">0 → <strong style={{ color: 'var(--bronze-glow)' }}>{previewPlan.changed_assignments}</strong></div>
              </div>
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, color: 'var(--text-muted)', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
            <span>Work window per day: 08:00–16:00 Regular · 16:00–20:00 Overtime</span>
            <div style={{ display: 'flex', gap: 12 }}>
              <span style={{ color: 'var(--steel-shine)' }}>■ Normal</span>
              <span style={{ color: 'var(--bronze-glow)' }}>■ Changed</span>
              <span style={{ color: 'var(--rust-ember)' }}>■ Rush / Downtime</span>
            </div>
          </div>

          {/* Day column headers */}
          <div style={{ display: 'grid', gridTemplateColumns: `repeat(${ganttDays}, 1fr)`, gap: 0, marginBottom: 8 }}>
            {Array.from({ length: ganttDays }, (_, idx) => idx + 1).map((d) => (
              <div key={d} className="mono" style={{
                fontSize: 11,
                fontWeight: 700,
                color: 'var(--bronze-glow)',
                textAlign: 'center',
                borderLeft: d > 1 ? '1px solid rgba(217,155,78,0.28)' : 'none',
                padding: '2px 0',
                background: 'rgba(18, 19, 22, 0.55)',
              }}>
                DAY {d} (08:00–20:00)
              </div>
            ))}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {factory.machines.map((m) => {
              const maxMin = ganttDays * MINUTES_PER_DAY
              const mOps = displayedAssignments
                .filter((a) => a.machine_id === m.id && a.start < maxMin)
                .sort((a, b) => a.start - b.start)
              const downtimes = (displayedDowntime?.[m.id] || [])
                .filter(([ds]) => ds < maxMin)

              return (
                <div key={m.id}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 13, marginBottom: 5 }}>
                    <strong className="mono" style={{ color: 'var(--bronze-glow)' }}>{m.id} · {m.name}</strong>
                    <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 11 }}>
                      [{m.capabilities.join(', ')}]
                    </span>
                  </div>
                  <div style={{
                    position: 'relative',
                    height: 42,
                    background: '#111316',
                    borderRadius: 6,
                    border: '1px solid #44382b',
                    overflow: 'hidden',
                    boxShadow: 'inset 0 2px 6px rgba(0,0,0,0.85)',
                  }}>
                    {Array.from({ length: ganttDays }, (_, idx) => idx).map((dIdx) => (
                      <div key={dIdx}>
                        <div style={{
                          position: 'absolute',
                          left: `${((dIdx + 2 / 3) * 100) / ganttDays}%`,
                          width: `${(100 / 3) / ganttDays}%`,
                          top: 0,
                          bottom: 0,
                          background: 'rgba(217, 155, 78, 0.06)',
                          borderLeft: '1px dashed rgba(217, 155, 78, 0.22)',
                        }} />
                        {dIdx > 0 && (
                          <div style={{
                            position: 'absolute',
                            left: `${(dIdx * 100) / ganttDays}%`,
                            top: 0,
                            bottom: 0,
                            width: 1,
                            background: 'rgba(217,155,78,0.34)',
                          }} />
                        )}
                      </div>
                    ))}

                    {downtimes.map(([ds, de], idx) => {
                      const leftPct = toWorkPct(ds, ganttDays)
                      const rightPct = toWorkPct(Math.min(de, maxMin), ganttDays)
                      return (
                        <div key={idx} title={`Downtime ${fmtTime(ds)} -> ${fmtTime(de)}`} style={{
                          position: 'absolute',
                          left: `${leftPct}%`,
                          width: `${Math.max(0.5, rightPct - leftPct)}%`,
                          top: 0,
                          bottom: 0,
                          background: 'repeating-linear-gradient(45deg, rgba(186,70,30,0.38), rgba(186,70,30,0.38) 6px, rgba(61,22,10,0.55) 6px, rgba(61,22,10,0.55) 12px)',
                          borderLeft: '1px solid var(--rust-ember)',
                          borderRight: '1px solid var(--rust-ember)',
                        }} />
                      )
                    })}

                    {mOps.map((op) => {
                      const isRush = rushSet.has(op.operation_id)
                      const isChanged = changedSet.has(op.operation_id)
                      const isFrozen = frozenSet.has(op.operation_id)
                      const leftPct = toWorkPct(op.start, ganttDays)
                      const rightPct = toWorkPct(Math.min(op.end, maxMin), ganttDays)
                      let bg = 'linear-gradient(180deg, #626773 0%, #3d4149 100%)'
                      let border = '#9aa0ab'
                      let txt = '#f4ece1'
                      if (isRush) {
                        bg = 'linear-gradient(180deg, #e36d2d 0%, #993412 100%)'
                        border = '#ffb085'
                      } else if (isChanged) {
                        bg = 'linear-gradient(180deg, #ebb663 0%, #9c6124 100%)'
                        border = '#ffe2ad'
                        txt = '#191007'
                      } else if (isFrozen) {
                        bg = 'linear-gradient(180deg, #3e4147 0%, #27292e 100%)'
                        border = '#6e737d'
                      }
                      return (
                        <div
                          key={op.operation_id}
                          title={`${op.operation_id} (${op.worker_id}) ${fmtTime(op.start)} -> ${fmtTime(op.end)}`}
                          className="mono"
                          style={{
                            position: 'absolute',
                            left: `calc(${leftPct}% + 1px)`,
                            width: `calc(${Math.max(1.5, rightPct - leftPct)}% - 2px)`,
                            top: 4,
                            bottom: 4,
                            background: bg,
                            border: `1px solid ${border}`,
                            borderRadius: 4,
                            color: txt,
                            fontSize: 11,
                            fontWeight: 800,
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            overflow: 'hidden',
                            whiteSpace: 'nowrap',
                            boxShadow: '0 2px 5px rgba(0,0,0,0.65)',
                          }}
                        >
                          {op.operation_id.replace('OP-', '')}
                        </div>
                      )
                    })}
                  </div>
                </div>
              )
            })}
          </div>
        </SteelCard>

        {/* Disruption Injector */}
        <SteelCard title="Disruption Injector" badge={<span className="badge badge-rust">SIMULATE</span>}>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginBottom: 10 }}>
            Preset Scenarios:
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10, marginBottom: 16 }}>
            {scenarios.map((sc) => (
              <button
                key={sc.filename}
                type="button"
                className="btn-steel"
                disabled={busy}
                onClick={() => triggerDisrupt({ preset: sc.filename, mode })}
                style={{
                  textAlign: 'left',
                  minHeight: 68,
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'center',
                }}
              >
                <div className="mono" style={{ color: 'var(--bronze-glow)', fontSize: 13, fontWeight: 700 }}>{sc.filename}</div>
                <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 3, lineHeight: 1.3 }}>{sc.summary}</div>
              </button>
            ))}
          </div>

          <div className="rust-seam" />

          <form onSubmit={handleCustomDisrupt} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 13, fontWeight: 700, letterSpacing: '0.05em', color: 'var(--bronze-glow)' }}>CUSTOM EVENT</span>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className={customType === 'machine_breakdown' ? 'btn-bronze' : 'btn-steel'}
                  onClick={() => setCustomType('machine_breakdown')}
                  style={{ padding: '6px 12px', fontSize: 11, textTransform: 'uppercase' }}
                >
                  Breakdown
                </button>
                <button
                  type="button"
                  className={customType === 'rush_order' ? 'btn-bronze' : 'btn-steel'}
                  onClick={() => setCustomType('rush_order')}
                  style={{ padding: '6px 12px', fontSize: 11, textTransform: 'uppercase' }}
                >
                  Rush Order
                </button>
              </div>
            </div>

            {customType === 'machine_breakdown' ? (
              <div style={{ display: 'grid', gridTemplateColumns: '0.9fr 1fr 1fr', gap: 10, alignItems: 'end' }}>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  Machine
                  <select className="forge-input" value={customMachine} onChange={(e) => setCustomMachine(e.target.value)}>
                    {factory.machines.map((m) => <option key={m.id} value={m.id}>{m.id}</option>)}
                  </select>
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  Start (Day / HH:MM)
                  <div style={{ display: 'flex', gap: 4 }}>
                    <select className="forge-input" style={{ width: 64 }} value={bdStartDay} onChange={(e) => setBdStartDay(Number(e.target.value))}>
                      {[1, 2, 3, 4, 5].map((d) => <option key={d} value={d}>D{d}</option>)}
                    </select>
                    <input type="time" className="forge-input" style={{ flex: 1 }} value={bdStartTime} onChange={(e) => setBdStartTime(e.target.value)} />
                  </div>
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  End (Day / HH:MM)
                  <div style={{ display: 'flex', gap: 4 }}>
                    <select className="forge-input" style={{ width: 64 }} value={bdEndDay} onChange={(e) => setBdEndDay(Number(e.target.value))}>
                      {[1, 2, 3, 4, 5].map((d) => <option key={d} value={d}>D{d}</option>)}
                    </select>
                    <input type="time" className="forge-input" style={{ flex: 1 }} value={bdEndTime} onChange={(e) => setBdEndTime(e.target.value)} />
                  </div>
                </label>
              </div>
            ) : (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 0.8fr', gap: 10, alignItems: 'end' }}>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  Arrival (Day / HH:MM)
                  <div style={{ display: 'flex', gap: 4 }}>
                    <select className="forge-input" style={{ width: 64 }} value={rushArrDay} onChange={(e) => setRushArrDay(Number(e.target.value))}>
                      {[1, 2, 3, 4, 5].map((d) => <option key={d} value={d}>D{d}</option>)}
                    </select>
                    <input type="time" className="forge-input" style={{ flex: 1 }} value={rushArrTime} onChange={(e) => setRushArrTime(e.target.value)} />
                  </div>
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  Due (Day / HH:MM)
                  <div style={{ display: 'flex', gap: 4 }}>
                    <select className="forge-input" style={{ width: 64 }} value={rushDueDay} onChange={(e) => setRushDueDay(Number(e.target.value))}>
                      {[1, 2, 3, 4, 5].map((d) => <option key={d} value={d}>D{d}</option>)}
                    </select>
                    <input type="time" className="forge-input" style={{ flex: 1 }} value={rushDueTime} onChange={(e) => setRushDueTime(e.target.value)} />
                  </div>
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  CNC Dur (min)
                  <input type="number" className="forge-input" value={rushDuration} onChange={(e) => setRushDuration(e.target.value)} />
                </label>
              </div>
            )}

            <button type="submit" className="btn-bronze" disabled={busy}>
              {busy ? 'Forging Recovery Plans...' : `Trigger Recovery (${mode.toUpperCase()})`}
            </button>
          </form>
        </SteelCard>
      </div>

      {/* Incident Intake (Machine Breakdowns Only) */}
      <div style={{ marginTop: 18 }}>
        <SteelCard
          title="Incident Intake (Machine Breakdowns)"
          badge={<span className="badge badge-steel">EN / HI / HINGLISH</span>}
        >
          <form onSubmit={handleParseIncident} style={{ display: 'flex', gap: 10, alignItems: 'end', flexWrap: 'wrap' }}>
            <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5, flex: '1 1 360px' }}>
              Shop-floor Message (English, Hindi, or Hinglish)
              <input
                type="text"
                className="forge-input"
                maxLength={1000}
                placeholder="e.g., M2 CNC Mill Beta kal subah 08:00 se shift end tak band hai"
                value={intakeMessage}
                onChange={(e) => {
                  const val = e.target.value
                  setIntakeMessage(val)
                  intakeReqRef.current.message = val
                  clearIntakeDraft()
                }}
              />
            </label>
            <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 5, width: 120 }}>
              Current Day
              <select
                className="forge-input"
                value={intakeCurrentDay}
                onChange={(e) => {
                  const dayVal = Number(e.target.value)
                  setIntakeCurrentDay(dayVal)
                  intakeReqRef.current.currentDay = dayVal
                  clearIntakeDraft()
                }}
              >
                {[1, 2, 3, 4, 5].map((d) => (
                  <option key={d} value={d}>Day {d}</option>
                ))}
              </select>
            </label>
            <button type="submit" className="btn-steel" disabled={intakeBusy || busy}>
              {intakeBusy ? 'Parsing...' : 'Parse Incident'}
            </button>
          </form>

          {intakeResult && !intakeResult.llm_available && (
            <div style={{
              marginTop: 12,
              padding: '10px 14px',
              borderRadius: 6,
              background: 'rgba(122, 44, 18, 0.35)',
              border: '1px solid var(--rust-bright)',
              color: '#ffd0b8',
              fontSize: 12,
            }}>
              <strong>LLM Unavailable:</strong> {intakeResult.error || 'Could not parse message.'} Please use the manual breakdown form above.
            </div>
          )}

          {intakeResult && intakeResult.draft && intakeResult.draft.is_machine_breakdown !== true && (
            <div style={{
              marginTop: 12,
              padding: '10px 14px',
              borderRadius: 6,
              background: 'rgba(122, 44, 18, 0.35)',
              border: '1px solid var(--rust-bright)',
              color: '#ffd0b8',
              fontSize: 12,
            }}>
              {intakeResult.field_errors?.schema || intakeResult.error ? (
                <>
                  <strong>Could Not Read Intake Reply:</strong>{' '}
                  {intakeResult.error || intakeResult.field_errors?.schema}{' '}
                  Please use the manual Disruption Injector form above.
                </>
              ) : (
                <>
                  <strong>Not a Machine Breakdown:</strong>{' '}
                  {intakeResult.field_errors?.is_machine_breakdown || 'Message does not describe a machine breakdown.'}{' '}
                  Please use the manual Disruption Injector form above (for rush orders or manual breakdowns).
                  {intakeResult.quotes?.is_machine_breakdown?.quote && (
                    <div className="mono" style={{ marginTop: 6, fontSize: 11, color: 'var(--text-dim)' }}>
                      Quote: &quot;{intakeResult.quotes.is_machine_breakdown.quote}&quot;
                      {intakeResult.quotes.is_machine_breakdown.matched === false ? ' [QUOTE NOT IN MESSAGE]' : ''}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {intakeResult && intakeResult.draft && intakeResult.draft.is_machine_breakdown === true && (
            <form onSubmit={handleConfirmDraft} style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid #382e23' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--bronze-glow)', textTransform: 'uppercase' }}>
                  Editable Breakdown Draft
                </span>
                <span className={`badge ${intakeResult.status === 'parsed' ? 'badge-bronze' : 'badge-rust'}`}>
                  {intakeResult.status === 'parsed' ? 'REVIEW REQUIRED' : 'INVALID DRAFT'}
                </span>
              </div>

              {intakeResult.error && (
                <div style={{ marginBottom: 10, fontSize: 12, color: 'var(--rust-ember)' }}>
                  {intakeResult.error}
                </div>
              )}

              {intakeResult.field_errors?.is_machine_breakdown && (
                <div style={{ marginBottom: 10, fontSize: 12, color: 'var(--rust-ember)' }}>
                  {intakeResult.field_errors.is_machine_breakdown}
                  {intakeResult.quotes?.is_machine_breakdown?.quote && (
                    <span className="mono" style={{ marginLeft: 8, color: 'var(--text-dim)' }}>
                      Quote: &quot;{intakeResult.quotes.is_machine_breakdown.quote}&quot;
                    </span>
                  )}
                </div>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10 }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 12, color: 'var(--text-muted)' }}>Machine</label>
                  <select
                    className="forge-input"
                    style={!draftMachine || intakeResult.field_errors?.machine_id ? { borderColor: 'var(--rust-bright)' } : undefined}
                    value={draftMachine}
                    onChange={(e) => setDraftMachine(e.target.value)}
                  >
                    <option value="">-- Select machine --</option>
                    {factory.machines.map((m) => (
                      <option key={m.id} value={m.id}>{m.id} · {m.name}</option>
                    ))}
                  </select>
                  <div className="mono" style={{ fontSize: 10, color: intakeResult.quotes?.machine_id?.matched === false ? 'var(--rust-ember)' : 'var(--text-dim)' }}>
                    Quote: {intakeResult.quotes?.machine_id?.quote ? `"${intakeResult.quotes.machine_id.quote}"` : 'none'}
                    {intakeResult.quotes?.machine_id?.matched === false ? ' [QUOTE NOT IN MESSAGE]' : ''}
                  </div>
                  {intakeResult.field_errors?.machine_id && (
                    <div style={{ fontSize: 11, color: 'var(--rust-ember)' }}>{intakeResult.field_errors.machine_id}</div>
                  )}
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 12, color: 'var(--text-muted)' }}>Day (1-5)</label>
                  <select
                    className="forge-input"
                    style={!draftDay || intakeResult.field_errors?.day ? { borderColor: 'var(--rust-bright)' } : undefined}
                    value={draftDay}
                    onChange={(e) => setDraftDay(e.target.value)}
                  >
                    <option value="">-- Select day --</option>
                    {[1, 2, 3, 4, 5].map((d) => (
                      <option key={d} value={String(d)}>Day {d}</option>
                    ))}
                  </select>
                  <div className="mono" style={{ fontSize: 10, color: intakeResult.quotes?.day?.matched === false ? 'var(--rust-ember)' : 'var(--text-dim)' }}>
                    Quote: {intakeResult.quotes?.day?.quote ? `"${intakeResult.quotes.day.quote}"` : 'none'}
                    {intakeResult.quotes?.day?.matched === false ? ' [QUOTE NOT IN MESSAGE]' : ''}
                  </div>
                  {intakeResult.field_errors?.day && (
                    <div style={{ fontSize: 11, color: 'var(--rust-ember)' }}>{intakeResult.field_errors.day}</div>
                  )}
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 12, color: 'var(--text-muted)' }}>Start (HH:MM)</label>
                  <input
                    type="time"
                    className="forge-input"
                    style={!draftStartTime || intakeResult.field_errors?.start_time ? { borderColor: 'var(--rust-bright)' } : undefined}
                    value={draftStartTime}
                    onChange={(e) => setDraftStartTime(e.target.value)}
                  />
                  <div className="mono" style={{ fontSize: 10, color: intakeResult.quotes?.start_time?.matched === false ? 'var(--rust-ember)' : 'var(--text-dim)' }}>
                    Quote: {intakeResult.quotes?.start_time?.quote ? `"${intakeResult.quotes.start_time.quote}"` : 'none'}
                    {intakeResult.quotes?.start_time?.matched === false ? ' [QUOTE NOT IN MESSAGE]' : ''}
                  </div>
                  {intakeResult.field_errors?.start_time && (
                    <div style={{ fontSize: 11, color: 'var(--rust-ember)' }}>{intakeResult.field_errors.start_time}</div>
                  )}
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 12, color: 'var(--text-muted)' }}>End (HH:MM)</label>
                  <input
                    type="time"
                    className="forge-input"
                    style={!draftEndTime || intakeResult.field_errors?.end_time ? { borderColor: 'var(--rust-bright)' } : undefined}
                    value={draftEndTime}
                    onChange={(e) => setDraftEndTime(e.target.value)}
                  />
                  <div className="mono" style={{ fontSize: 10, color: intakeResult.quotes?.end_time?.matched === false ? 'var(--rust-ember)' : 'var(--text-dim)' }}>
                    Quote: {intakeResult.quotes?.end_time?.quote ? `"${intakeResult.quotes.end_time.quote}"` : 'none'}
                    {intakeResult.quotes?.end_time?.matched === false ? ' [QUOTE NOT IN MESSAGE]' : ''}
                  </div>
                  {intakeResult.field_errors?.end_time && (
                    <div style={{ fontSize: 11, color: 'var(--rust-ember)' }}>{intakeResult.field_errors.end_time}</div>
                  )}
                </div>
              </div>

              <div style={{ marginTop: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <span style={{ fontSize: 11, color: 'var(--text-dim)' }}>
                  Quotes only show text found in the message; check every value before confirming.
                </span>
                <button
                  type="submit"
                  className="btn-bronze"
                  disabled={intakeBusy || busy || !draftMachine || !draftDay || !draftStartTime || !draftEndTime}
                >
                  Confirm &amp; Run Recovery ({mode.toUpperCase()})
                </button>
              </div>
            </form>
          )}
        </SteelCard>
      </div>

      {/* Pareto Recovery Options & Approval */}
      {runData && (
        <div style={{ marginTop: 22 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 10 }}>
            <h2 style={{ margin: 0, fontSize: 16, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--bronze-glow)' }}>
              Pareto-Optimal Recovery Plans ({runData.pareto_plans.length})
            </h2>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <span className={`badge ${runData.has_failed_or_fallback_turns ? 'badge-rust' : 'badge-bronze'}`}>
                MODE: {runData.overall_mode}
              </span>
              {runData.approved && <span className="badge badge-steel">APPROVED</span>}
              <span className="badge badge-steel">
                {runData.http_calls_used} HTTP CALLS · {runData.elapsed_seconds}s
              </span>
            </div>
          </div>

          {runData.failures && runData.failures.length > 0 && (
            <div style={{
              marginBottom: 14,
              padding: '10px 14px',
              borderRadius: 6,
              background: 'rgba(122, 44, 18, 0.35)',
              border: '1px solid var(--rust-bright)',
              color: '#ffd0b8',
              fontSize: 12,
            }}>
              <strong>RUN FAILURES / FALLBACKS:</strong>
              <ul style={{ margin: '6px 0 0 18px', padding: 0 }}>
                {runData.failures.map((f, idx) => <li key={idx}>{f}</li>)}
              </ul>
            </div>
          )}

          <div className="grid-pareto">
            {runData.pareto_plans.map((p) => {
              const isSelected = p.plan_id === previewPlanId
              const isRecommended = runData.coordinator_choice?.recommended_plan_id === p.plan_id
              return (
                <SteelCard
                  key={p.plan_id}
                  active={isSelected}
                  onClick={() => setPreviewPlanId(p.plan_id)}
                  title={p.plan_id}
                  badge={
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      {isRecommended && <span className="badge badge-bronze">COORDINATOR PICK</span>}
                      <span
                        className={`badge ${
                          p.source.startsWith('LLM:')
                            ? 'badge-bronze'
                            : p.source.startsWith('RULE:')
                              ? 'badge-rust'
                              : 'badge-steel'
                        }`}
                      >
                        {p.source}
                      </span>
                      {p.found_by_both && <span className="badge badge-bronze">BOTH</span>}
                    </div>
                  }
                >
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 12, marginBottom: 12 }}>
                    <div>Late Orders: <strong className="mono" style={{ color: p.late_orders > 0 ? 'var(--rust-ember)' : 'var(--bronze-glow)' }}>{p.late_orders}</strong></div>
                    <div>Late Penalty: <strong className="mono">₹{p.late_penalty.toLocaleString()}</strong></div>
                    <div>Overtime Cost: <strong className="mono">₹{p.overtime_cost.toLocaleString()}</strong></div>
                    <div>Changed Ops: <strong className="mono">{p.changed_assignments}</strong></div>
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 12 }}>
                    Strategy: <span className="mono">{p.sequencing} · {p.change_mode} · {p.allow_overtime ? 'OT' : 'NO_OT'}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-bronze"
                    style={{ width: '100%' }}
                    disabled={approvalDisabled}
                    onClick={(e) => {
                      e.stopPropagation()
                      handleApprove(p.plan_id)
                    }}
                  >
                    {runData.approved ? 'Run Already Approved' : `Approve & Commit ${p.plan_id}`}
                  </button>
                </SteelCard>
              )
            })}
          </div>

          {/* Coordinator + Agent/Rule Proposals + Random Baseline */}
          <div className="grid-2" style={{ marginTop: 18 }}>
            <SteelCard title={proposalLogTitle} badge={<span className="badge badge-steel">{runData.agent_turns.length} TURNS</span>}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 340, overflowY: 'auto' }}>
                {runData.agent_turns.map((t, i) => (
                  <div key={i} style={{
                    padding: '10px 12px',
                    background: '#141518',
                    borderRadius: 6,
                    border: '1px solid #382e23',
                  }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                      <strong style={{ color: 'var(--bronze-glow)' }}>
                        Round {t.round_num} · {t.agent_name}
                      </strong>
                      <span className={`badge ${t.mode_used === 'LIVE' ? 'badge-bronze' : 'badge-rust'}`}>
                        {t.mode_used}
                      </span>
                    </div>
                    {t.mode_used === 'LIVE' && t.critique && (
                      <div style={{ fontSize: 10, color: 'var(--text-dim)', textTransform: 'uppercase', marginBottom: 2 }}>
                        AI commentary (not verified)
                      </div>
                    )}
                    <div style={{ fontSize: 12, color: 'var(--text-primary)' }}>
                      {t.critique || t.error}
                    </div>
                    {t.evaluated_plans.length > 0 && (
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
                        {t.evaluated_plans.map((ep, j) => {
                          const label =
                            ep.status === 'DUPLICATE'
                              ? `DUPLICATE of ${ep.ref_id}`
                              : ep.status === 'DOMINATED'
                                ? `DOMINATED by ${ep.ref_id}`
                                : ep.status === 'NEW'
                                  ? `NEW (${ep.plan_id})`
                                  : `REJECTED`
                          return (
                            <span key={j} className={`badge ${ep.accepted ? 'badge-steel' : 'badge-rust'}`}>
                              {label}
                            </span>
                          )
                        })}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </SteelCard>

            <SteelCard title="Coordinator & Random Baseline" badge={<span className="badge badge-bronze">{runData.coordinator_mode_used}</span>}>
              {runData.coordinator_choice && (
                <div style={{ marginBottom: 14 }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--bronze-glow)' }}>
                    Recommended: {runData.coordinator_choice.recommended_plan_id}
                  </div>
                  {runData.coordinator_explanation && (
                    <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 5 }}>
                      <div style={{ fontSize: 10, color: 'var(--text-dim)', textTransform: 'uppercase' }}>
                        Verified comparison ({runData.coordinator_explanation.alternative_count} alternative{runData.coordinator_explanation.alternative_count === 1 ? '' : 's'} in final set)
                      </div>
                      {runData.coordinator_explanation.comparisons.map((c) => {
                        const fmt = (v) => (c.unit ? `₹${v.toLocaleString()}` : String(v))
                        const dBest = c.delta_vs_best_alt
                        const dWorst = c.delta_vs_worst_alt
                        const rankCls =
                          c.rank === 'best' || c.rank === 'tied best'
                            ? 'badge-bronze'
                            : c.rank === 'worst'
                              ? 'badge-rust'
                              : 'badge-steel'
                        return (
                          <div
                            key={c.metric}
                            className="mono"
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              gap: 8,
                              fontSize: 11,
                              padding: '4px 6px',
                              background: '#141518',
                              borderRadius: 4,
                              border: '1px solid #2c251d',
                            }}
                          >
                            <span style={{ color: 'var(--text-primary)' }}>
                              {c.label}: <strong>{fmt(c.value)}</strong>
                              {runData.coordinator_explanation.alternative_count > 0 && (
                                <span style={{ color: 'var(--text-dim)', marginLeft: 6 }}>
                                  (vs best alt {c.best_alt_id}={fmt(c.best_alt_value)}: {dBest > 0 ? `+${dBest.toLocaleString()}` : dBest.toLocaleString()}; vs worst {c.worst_alt_id}={fmt(c.worst_alt_value)}: {dWorst > 0 ? `+${dWorst.toLocaleString()}` : dWorst.toLocaleString()})
                                </span>
                              )}
                            </span>
                            <span className={`badge ${rankCls}`} style={{ flexShrink: 0 }}>
                              {c.rank.toUpperCase()}
                            </span>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}

              <div className="rust-seam" />

              {runData.is_hybrid && runData.rule_report && runData.llm_report && runData.combined_report ? (
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--bronze-glow)', marginBottom: 8 }}>
                    GROUP MEASURES vs 20-SEED RANDOM BASELINE
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table className="mono" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11, color: 'var(--text-primary)' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid #382e23', color: 'var(--text-muted)', textAlign: 'left' }}>
                          <th style={{ padding: '4px 6px' }}>GROUP</th>
                          <th style={{ padding: '4px 6px' }}>EVALS</th>
                          <th style={{ padding: '4px 6px' }}>NEW SCHED</th>
                          <th style={{ padding: '4px 6px' }}>NEW PARETO</th>
                          <th style={{ padding: '4px 6px' }}>SURVIVED</th>
                          <th style={{ padding: '4px 6px' }}>RND NEW PARETO</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[
                          ['RULE', runData.rule_report],
                          ['LLM', runData.llm_report],
                          ['COMBINED', runData.combined_report],
                        ].map(([label, grp]) => {
                          const rp = grp.random_summary.new_pareto_points
                          return (
                            <tr key={label} style={{ borderBottom: '1px solid rgba(56,46,35,0.45)' }}>
                              <td style={{ padding: '5px 6px', fontWeight: 700, color: label === 'LLM' ? 'var(--bronze-glow)' : label === 'RULE' ? 'var(--rust-ember)' : 'var(--text-primary)' }}>{label}</td>
                              <td style={{ padding: '5px 6px' }}>{grp.unique_evals}</td>
                              <td style={{ padding: '5px 6px' }}>{grp.new_non_grid_schedules}</td>
                              <td style={{ padding: '5px 6px' }}>{grp.new_pareto_points}</td>
                              <td style={{ padding: '5px 6px' }}>{grp.survived_in_final_pareto}</td>
                              <td style={{ padding: '5px 6px' }}>{rp.min}/{rp.median}/{rp.max}</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--bronze-glow)', marginBottom: 6 }}>
                    AGENTS vs {runData.random_summary.seeds}-SEED RANDOM ({runData.unique_agent_evals} EVALS)
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <div>
                      new_non_grid_schedules: Agents=<strong>{runData.agent_measures.new_non_grid_schedules}</strong> | Random min/med/max=<strong>{runData.random_summary.new_non_grid_schedules.min}/{runData.random_summary.new_non_grid_schedules.median}/{runData.random_summary.new_non_grid_schedules.max}</strong>
                    </div>
                    <div>
                      grid_pareto_dominated: Agents=<strong>{runData.agent_measures.grid_pareto_dominated}</strong> | Random min/med/max=<strong>{runData.random_summary.grid_pareto_dominated.min}/{runData.random_summary.grid_pareto_dominated.median}/{runData.random_summary.grid_pareto_dominated.max}</strong>
                    </div>
                    <div>
                      new_pareto_points: Agents=<strong>{runData.agent_measures.new_pareto_points}</strong> | Random min/med/max=<strong>{runData.random_summary.new_pareto_points.min}/{runData.random_summary.new_pareto_points.median}/{runData.random_summary.new_pareto_points.max}</strong>
                    </div>
                  </div>
                  {runData.agent_measures.new_pareto_points === 0 && runData.agent_measures.grid_pareto_dominated === 0 && (
                    <div style={{ marginTop: 8, fontSize: 12, color: 'var(--rust-ember)', fontWeight: 700 }}>
                      Agents added no Pareto improvement over the deterministic grid.
                    </div>
                  )}
                </>
              )}
            </SteelCard>
          </div>
        </div>
      )}
    </div>
  )
}
