import {
  AlertTriangle, Cpu, Fuel, Gauge, Leaf, Plane,
  Route, Timer, Wallet,
} from 'lucide-react';
import type { OptimizeResult, ValidationResult } from '../../services/api';

/**
 * İki ayrı karşılaştırma paneli:
 *
 *   1) 4B RL (ML) vs GERÇEK UÇUŞ  → 4B PPO ajanının rotası vs OpenSky ADS-B gerçeği
 *   2) 4B RL (ML) vs STATİK FİZİK → 4B PPO ajanı (step-climb + dinamik CI) vs Statik 2B A*
 *
 * Paneller bilinçli olarak ayrıdır; gerçek uçuş farklı bir uçak tipiyle
 * yeniden planlanabileceği için mutlak değerler fizik tablosuna karıştırılmaz.
 */

const fmt = (value: number | null | undefined, digits = 0) =>
  value == null ? '—' : value.toLocaleString('tr-TR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

const pct = (base: number, value: number) =>
  base > 0 ? ((value - base) / base) * 100 : 0;

const signedPct = (value: number | null | undefined) =>
  value == null ? '—' : (value >= 0 ? '+' : '') + fmt(value, 1) + '%';

function Kpi({
  label, value, sub, tone = 'violet', icon,
}: {
  label: string;
  value: string;
  sub: string;
  tone?: 'violet' | 'amber' | 'emerald' | 'cyan' | 'red';
  icon?: React.ReactNode;
}) {
  const tones: Record<string, string> = {
    violet: 'border-violet-500/25 bg-violet-500/5 text-violet-300',
    amber: 'border-amber-500/25 bg-amber-500/5 text-amber-300',
    emerald: 'border-emerald-500/25 bg-emerald-500/5 text-emerald-300',
    cyan: 'border-cyan-500/25 bg-cyan-500/5 text-cyan-300',
    red: 'border-red-500/25 bg-red-500/5 text-red-300',
  };
  return (
    <div className={'rounded-lg border p-2 ' + tones[tone]}>
      <div className="text-[8px] text-gray-500 flex items-center gap-1">
        {icon}{label}
      </div>
      <div className="mt-0.5 text-base font-bold tabular-nums truncate">{value}</div>
      <div className="text-[8px] text-gray-500 tabular-nums leading-snug">{sub}</div>
    </div>
  );
}

function SavingsGrid({
  fuel, fuelPct, time, timePct, co2, co2Pct, cost, costPct,
}: {
  fuel: number | null;
  fuelPct: number | null;
  time: number | null;
  timePct: number | null;
  co2: number | null;
  co2Pct: number | null;
  cost: number | null;
  costPct: number | null;
}) {
  const cells = [
    { icon: <Fuel size={9} />, label: 'YAKIT', value: fuel, suffix: 'kg', p: fuelPct },
    { icon: <Timer size={9} />, label: 'SÜRE', value: time, suffix: 'dk', p: timePct },
    { icon: <Leaf size={9} />, label: 'CO₂', value: co2, suffix: 'kg', p: co2Pct },
    { icon: <Wallet size={9} />, label: 'MALİYET', value: cost, suffix: 'USD', p: costPct },
  ];
  return (
    <div className="grid grid-cols-2 gap-1.5">
      {cells.map(cell => (
        <div key={cell.label} className="rounded-md border border-gray-800 bg-black/25 px-2 py-1.5">
          <div className="flex items-center justify-between text-[8px] text-gray-500">
            <span className="flex items-center gap-1">{cell.icon}{cell.label}</span>
            <span className={cell.p != null && cell.p >= 0 ? 'text-emerald-400' : 'text-red-400'}>
              {cell.p == null ? '—' : (cell.p >= 0 ? '−%' : '+%') + fmt(Math.abs(cell.p), 1)}
            </span>
          </div>
          <div className="mt-0.5 text-[12px] font-bold tabular-nums text-white">
            {fmt(cell.value, cell.suffix === 'dk' ? 1 : 0)}
            <span className="ml-0.5 text-[8px] font-normal text-gray-500">{cell.suffix}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function Row({
  label, a, b, unit, digits = 0, delta, aLabel, bLabel, prefix,
}: {
  label: string;
  a: number | null | undefined;
  b: number | null | undefined;
  unit: string;
  digits?: number;
  delta?: number | null;
  aLabel?: string;
  bLabel?: string;
  prefix?: string;
}) {
  return (
    <div className="grid grid-cols-[58px_1fr_1fr_54px] items-center gap-1 border-b border-gray-800/70 py-1.5 last:border-0">
      <span className="text-[8px] text-gray-500">{label}</span>
      <span className="text-right text-[10px] text-gray-300 tabular-nums">
        {prefix}{fmt(a, digits)}<span className="ml-0.5 text-[7px] text-gray-600">{unit}</span>
        {aLabel && <span className="block text-[7px] text-gray-700">{aLabel}</span>}
      </span>
      <span className="text-right text-[10px] text-violet-300 tabular-nums">
        {prefix}{fmt(b, digits)}<span className="ml-0.5 text-[7px] text-gray-600">{unit}</span>
        {bLabel && <span className="block text-[7px] text-violet-500/60">{bLabel}</span>}
      </span>
      <span className="text-right text-[8px] tabular-nums text-gray-500">{signedPct(delta)}</span>
    </div>
  );
}

function TableHead({ left = '2B FİZİK', right = '4B RL' }: { left?: string; right?: string }) {
  return (
    <div className="grid grid-cols-[58px_1fr_1fr_54px] gap-1 border-b border-gray-800 pb-1 text-[7px] text-gray-600">
      <span />
      <span className="text-right">{left}</span>
      <span className="text-right text-violet-400/80">{right}</span>
      <span className="text-right">FARK</span>
    </div>
  );
}

function PanelHeader({
  title, subtitle, tone = 'violet', icon, right,
}: {
  title: string;
  subtitle: string;
  tone?: 'violet' | 'amber';
  icon: React.ReactNode;
  right?: React.ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-2 mb-2.5">
      <div className="min-w-0">
        <h2 className={'text-[12px] font-bold flex items-center gap-1.5 ' + (tone === 'amber' ? 'text-amber-300' : 'text-violet-300')}>
          {icon}{title}
        </h2>
        <p className="mt-0.5 text-[8px] text-gray-500 leading-snug">{subtitle}</p>
      </div>
      {right}
    </div>
  );
}

export default function ComparisonPanel({
  result,
  validation,
  validationLoading,
  validationError,
  historyHours,
  openskyConfigured,
}: {
  result: OptimizeResult;
  validation: ValidationResult | null;
  validationLoading: boolean;
  validationError: string;
  onRefresh?: () => void;
  historyHours: number;
  openskyConfigured: boolean;
}) {
  const std = result.standard_route;
  const opt = result.optimized_route;
  const staticPhys = result.static_physics_route;
  const rl = result.rl_agent;
  const rlAvailable = Boolean(rl?.available);
  const routeSel = result.route_selection;

  const fuelPrice = result.comparison_basis.fuel_price_usd_per_kg ?? 0.8;
  const timePrice = result.comparison_basis.time_cost_usd_per_min ?? 25;
  const co2Price = 0.08;
  const rawW = result.comparison_basis.weights ?? { fuel: 0.4, time: 0.35, co2: 0.25 };
  const wSum = (rawW.fuel ?? 0) + (rawW.time ?? 0) + (rawW.co2 ?? 0);
  const wf = wSum > 0 ? (rawW.fuel ?? 0.4) / wSum : 0.4;
  const wt = wSum > 0 ? (rawW.time ?? 0.35) / wSum : 0.35;
  const wc = wSum > 0 ? (rawW.co2 ?? 0.25) / wSum : 0.25;

  // Ham işletme maliyeti (gerçek uçuş karşılaştırması için)
  const totalCost = (fuel: number, time: number, co2: number) =>
    fuel * fuelPrice + time * timePrice + co2 * co2Price;

  // Ağırlıklı optimizasyon skoru (backend score_usd ile birebir aynı amaç fonksiyonu)
  const weightedScore = (fuel: number, time: number, co2: number) =>
    wf * fuel * fuelPrice + wt * time * timePrice + wc * co2 * co2Price;

  const stdCost = result.savings.score_standard_usd ?? weightedScore(std.estimated_fuel_kg, std.estimated_time_min, std.co2_emission_kg);
  const rlCost = result.savings.score_optimized_usd ?? weightedScore(opt.estimated_fuel_kg, opt.estimated_time_min, opt.co2_emission_kg);
  const staticCost = staticPhys
    ? (staticPhys.score_usd ?? weightedScore(staticPhys.estimated_fuel_kg, staticPhys.estimated_time_min, staticPhys.co2_emission_kg))
    : rlCost;

  // RL tasarrufu: Standart (en kısa) → 4B RL Optimize
  const rlSavings = {
    fuel: std.estimated_fuel_kg - opt.estimated_fuel_kg,
    fuelPct: std.estimated_fuel_kg > 0 ? ((std.estimated_fuel_kg - opt.estimated_fuel_kg) / std.estimated_fuel_kg) * 100 : 0,
    time: std.estimated_time_min - opt.estimated_time_min,
    timePct: std.estimated_time_min > 0 ? ((std.estimated_time_min - opt.estimated_time_min) / std.estimated_time_min) * 100 : 0,
    co2: std.co2_emission_kg - opt.co2_emission_kg,
    co2Pct: std.co2_emission_kg > 0 ? ((std.co2_emission_kg - opt.co2_emission_kg) / std.co2_emission_kg) * 100 : 0,
    cost: stdCost - rlCost,
    costPct: stdCost > 0 ? ((stdCost - rlCost) / stdCost) * 100 : 0,
  };

  // Statik 2B A* tasarrufu: Standart → Statik 2B A*
  const staticSavings = staticPhys
    ? {
        fuel: std.estimated_fuel_kg - staticPhys.estimated_fuel_kg,
        time: std.estimated_time_min - staticPhys.estimated_time_min,
        co2: std.co2_emission_kg - staticPhys.co2_emission_kg,
        cost: stdCost - staticCost,
      }
    : { fuel: 0, time: 0, co2: 0, cost: 0 };

  // Gerçek uçuş doğrulama
  const actual = validation?.available ? validation.actual : undefined;
  const vOpt = validation?.available ? validation.optimized : undefined;
  const flight = validation?.flight;
  const hasFlight = Boolean(validation?.available && actual);
  const trackComparable = Boolean(hasFlight && validation?.reliable === true);
  const typeMismatch = Boolean(
    flight?.aircraft_type && flight.aircraft_type !== result.aircraft_type
  );

  const vOptCost = vOpt ? totalCost(vOpt.fuel_kg, vOpt.time_min, vOpt.co2_kg) : null;
  const actualCost = actual ? totalCost(actual.fuel_kg, actual.time_min, actual.co2_kg) : null;

  const vsActualFuelSaved = vOpt && actual ? actual.fuel_kg - vOpt.fuel_kg : null;
  const vsActualTimeSaved = vOpt && actual ? actual.time_min - vOpt.time_min : null;
  const vsActualTimePct = vOpt && actual && actual.time_min > 0
    ? ((actual.time_min - vOpt.time_min) / actual.time_min) * 100 : null;
  const vsActualCostSaved = actualCost != null && vOptCost != null ? actualCost - vOptCost : null;
  const vsActualCostPct = actualCost != null && vOptCost != null && actualCost > 0
    ? ((actualCost - vOptCost) / actualCost) * 100 : null;

  const vsStaticTimeSaved = staticPhys ? staticPhys.estimated_time_min - opt.estimated_time_min : null;
  const vsStaticTimePct = staticPhys && staticPhys.estimated_time_min > 0
    ? ((staticPhys.estimated_time_min - opt.estimated_time_min) / staticPhys.estimated_time_min) * 100 : null;
  const vsStaticCostSaved = staticPhys ? staticCost - rlCost : null;
  const vsStaticCostPct = staticPhys && staticCost > 0
    ? ((staticCost - rlCost) / staticCost) * 100 : null;
  const vsStaticFuelSaved = staticPhys ? staticPhys.estimated_fuel_kg - opt.estimated_fuel_kg : null;

  const realSavingsBase = hasFlight && actual && vOpt
    ? {
        fuel: actual.fuel_kg - vOpt.fuel_kg,
        fuelPct: actual.fuel_kg > 0 ? ((actual.fuel_kg - vOpt.fuel_kg) / actual.fuel_kg) * 100 : 0,
        time: actual.time_min - vOpt.time_min,
        timePct: actual.time_min > 0 ? ((actual.time_min - vOpt.time_min) / actual.time_min) * 100 : 0,
        co2: actual.co2_kg - vOpt.co2_kg,
        co2Pct: actual.co2_kg > 0 ? ((actual.co2_kg - vOpt.co2_kg) / actual.co2_kg) * 100 : 0,
        cost: (actualCost ?? 0) - (vOptCost ?? 0),
        costPct: actualCost && vOptCost ? ((actualCost - vOptCost) / actualCost) * 100 : null,
        scope: (flight?.callsign || 'ADS-B') + ' → 4B RL (' + (flight?.aircraft_type || 'gerçek tip') + ')',
      }
    : {
        ...rlSavings,
        scope: result.aircraft_type + ' · seçili tip',
      };

  const valMetrics = rl?.model_metrics;
  const maxDays = Math.max(1, Math.round(historyHours / 24));
  const sw = validation?.search_window;
  const searchBadge = !openskyConfigured
    ? 'anonim 12 saat'
    : validationLoading
      ? '1g → +1g aranıyor'
      : sw
        ? (validation?.available
          ? `${sw.searched_days}. günde bulundu (${sw.searched_hours}s)`
          : `${sw.searched_days} gün tarandı (${sw.searched_hours}s)`)
        : `maks. ${maxDays} gün`;

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between px-1">
        <h2 className="text-[11px] font-bold text-white font-mono tracking-wide">ROTA KARŞILAŞTIRMA</h2>
        <span className="text-[7px] px-1.5 py-0.5 rounded border border-violet-500/25 text-violet-300 bg-violet-500/5">
          4B RL (PPO) · İKİ AYRI KIYAS
        </span>
      </div>

      {/* ═══════════════ 1. 4B RL (ML) vs GERÇEK UÇUŞ ═══════════════ */}
      <section className="glass-card rounded-xl p-4 fade-in-up border-violet-500/25" data-testid="ml-real-panel">
        <PanelHeader
          title="ML (4B RL) vs GERÇEK UÇUŞ"
          subtitle="4B PPO ajanımızın rotası ile son gerçek OpenSky ADS-B uçuşunun birebir kıyası."
          tone="violet"
          icon={<Plane size={13} />}
        />

        {!validationLoading && trackComparable && (
          <div className="grid grid-cols-2 gap-1.5">
            <Kpi
              label="SÜRE KAZANCI"
              value={vsActualTimeSaved != null ? (vsActualTimeSaved >= 0 ? '−' : '+') + fmt(Math.abs(vsActualTimeSaved), 1) + ' dk' : '—'}
              sub={vsActualTimePct != null && vOpt && actual
                ? (vsActualTimePct >= 0 ? '%' + fmt(vsActualTimePct, 1) + ' daha hızlı' : '%' + fmt(Math.abs(vsActualTimePct), 1) + ' uzun') + ' · ' + fmt(vOpt.time_min, 1) + ' vs ' + fmt(actual.time_min, 1) + ' dk'
                : 'ADS-B izi bekleniyor'}
              tone={vsActualTimeSaved != null && vsActualTimeSaved >= 0 ? 'emerald' : 'amber'}
              icon={<Timer size={9} />}
            />
            <Kpi
              label="MALİYET KAZANCI"
              value={vsActualCostSaved != null ? (vsActualCostSaved >= 0 ? '−$' : '+$') + fmt(Math.abs(vsActualCostSaved)) : '—'}
              sub={vsActualCostPct != null && vsActualFuelSaved != null
                ? (vsActualCostPct >= 0 ? '%' + fmt(vsActualCostPct, 1) + ' tasarruf' : '%' + fmt(Math.abs(vsActualCostPct), 1) + ' fazla') + ' · ' + (vsActualFuelSaved >= 0 ? '−' : '+') + fmt(Math.abs(vsActualFuelSaved)) + ' kg yakıt'
                : 'ADS-B izi bekleniyor'}
              tone={vsActualCostSaved != null && vsActualCostSaved >= 0 ? 'emerald' : 'amber'}
              icon={<Wallet size={9} />}
            />
          </div>
        )}

        {!validationLoading && trackComparable && (
          <div className="mt-2 rounded-lg border border-gray-800 bg-black/25 p-2">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[9px] font-bold text-white">4B RL KAZANCI · GERÇEK UÇUŞ → 4B RL</span>
              <span className="text-[7px] text-gray-500">{realSavingsBase.scope}</span>
            </div>
            <SavingsGrid
              fuel={realSavingsBase.fuel} fuelPct={realSavingsBase.fuelPct}
              time={realSavingsBase.time} timePct={realSavingsBase.timePct}
              co2={realSavingsBase.co2} co2Pct={realSavingsBase.co2Pct}
              cost={realSavingsBase.cost} costPct={realSavingsBase.costPct}
            />
          </div>
        )}

        <div className="mt-2 rounded-lg border border-amber-500/20 bg-amber-500/5 p-2">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[9px] font-bold text-amber-300 flex items-center gap-1">
              <Plane size={9} /> 4B RL vs GERÇEK · UÇUŞ DETAYI
            </span>
            <span className="text-[7px] text-gray-500">
              {searchBadge}
            </span>
          </div>

          {validationLoading && (
            <p className="text-[9px] text-gray-400 leading-snug">
              {openskyConfigured
                ? `Birebir ${result.aircraft_type} uçuşu aranıyor (1. günden başlayıp bulamadıkça +1 gün genişletilir, maks. ${maxDays} gün)…`
                : 'Son 12 saatte gerçek uçuş aranıyor (anonim OpenSky limiti)…'}
            </p>
          )}
          {!validationLoading && validationError && (
            <p className="text-[9px] text-red-300/90 leading-snug">
              <AlertTriangle size={9} className="inline mr-1" /> {validationError}
            </p>
          )}
          {!validationLoading && !validationError && validation && !validation.available && (
            <p className="text-[9px] text-amber-300/90 leading-snug">
              <AlertTriangle size={9} className="inline mr-1" /> {validation.reason || 'Uygun gerçek uçuş bulunamadı.'}
            </p>
          )}

          {!validationLoading && !validationError && hasFlight && actual && !trackComparable && (
            <div className="space-y-1.5" data-testid="ml-real-unreliable">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-bold text-white truncate">
                  {flight?.callsign || flight?.icao24 || 'ADS-B uçuşu'}
                </span>
                <span className="text-[8px] text-amber-300 shrink-0">
                  {flight?.aircraft_type || '—'}
                  {flight?.performance_proxy ? ' → ' + flight.performance_type : ''}
                </span>
              </div>
              <div className="text-[8px] text-gray-500 truncate">
                {flight?.operator || '—'} · {flight?.registration || '—'} · {actual.track_points} iz noktası
              </div>
              <div className="rounded-lg border border-amber-500/25 bg-amber-500/5 p-2 space-y-1.5">
                <p className="text-[9px] font-bold text-amber-300 flex items-center gap-1">
                  <AlertTriangle size={9} /> İZ KARŞILAŞTIRMA İÇİN YETERLİ DEĞİL
                </p>
                <p className="text-[8px] text-amber-200/90 leading-snug">
                  {validation?.reliability_note || 'ADS-B izi eksik veya kopuk; tasarruf rakamı üretilmedi.'}
                </p>
                <div className="grid grid-cols-3 gap-1 text-[8px]">
                  <div className="rounded border border-gray-800 bg-black/25 px-1.5 py-1">
                    <span className="block text-[7px] text-gray-500">İZ SÜRESİ</span>
                    <span className="text-amber-300 tabular-nums">{fmt(actual.time_min, 1)} dk</span>
                  </div>
                  <div className="rounded border border-gray-800 bg-black/25 px-1.5 py-1">
                    <span className="block text-[7px] text-gray-500">MESAFE</span>
                    <span className="text-amber-300 tabular-nums">{fmt(actual.distance_nm)} nm</span>
                  </div>
                  <div className="rounded border border-gray-800 bg-black/25 px-1.5 py-1">
                    <span className="block text-[7px] text-gray-500">İZ NOKTASI</span>
                    <span className="text-amber-300 tabular-nums">{actual.track_points}</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {!validationLoading && hasFlight && actual && trackComparable && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-bold text-white truncate">
                  {flight?.callsign || flight?.icao24 || 'ADS-B uçuşu'}
                </span>
                <span className="text-[8px] text-violet-300 shrink-0">
                  {flight?.aircraft_type || '—'}
                  {flight?.performance_proxy ? ' → ' + flight.performance_type : ''}
                </span>
              </div>
              <div className="text-[8px] text-gray-500 truncate flex items-center gap-1.5">
                <span className="truncate">
                  {flight?.operator || '—'} · {flight?.registration || '—'} · {actual.track_points} iz noktası
                </span>
                {sw?.exact_type_match && !typeMismatch && (
                  <span className="shrink-0 text-[7px] px-1 py-0.2 rounded border border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
                    Birebir {flight?.aircraft_type}
                  </span>
                )}
              </div>

              {typeMismatch && (
                <p className="text-[8px] text-amber-300/90 leading-snug rounded border border-amber-500/20 bg-amber-500/5 px-1.5 py-1">
                  <AlertTriangle size={9} className="inline mr-1" />
                  Son {sw?.searched_days ?? maxDays} günde bu rotada birebir {result.aircraft_type} uçuşu bulunamadı; en yakın gerçek uçuş olan {flight?.callsign || 'ADS-B'} ({flight?.aircraft_type}) seçilip aynı tiple yeniden planlandı.
                </p>
              )}

              <div className="grid grid-cols-[58px_1fr_1fr] gap-1 pt-1 text-[7px] text-gray-600">
                <span />
                <span className="text-right text-violet-400/80">4B RL</span>
                <span className="text-right text-amber-400/80">GERÇEK</span>
              </div>
              {[
                { label: 'SÜRE', m: vOpt?.time_min, a: actual.time_min, unit: 'dk', digits: 1 },
                { label: 'YAKIT', m: vOpt?.fuel_kg, a: actual.fuel_kg, unit: 'kg', digits: 0 },
                { label: 'CO₂', m: vOpt?.co2_kg, a: actual.co2_kg, unit: 'kg', digits: 0 },
                { label: 'MALİYET', m: vOptCost, a: actualCost, unit: 'USD', digits: 0 },
              ].map(row => (
                <div key={row.label} className="grid grid-cols-[58px_1fr_1fr] items-center gap-1 border-t border-gray-800/60 py-1 text-[10px]">
                  <span className="text-[8px] text-gray-500">{row.label}</span>
                  <span className="text-right text-violet-300 tabular-nums">{fmt(row.m, row.digits)}</span>
                  <span className="text-right text-amber-300 tabular-nums">{fmt(row.a, row.digits)}</span>
                </div>
              ))}

              <p className="text-[7px] text-gray-600 leading-snug">
                Her iki rota aynı OpenAP fizik motoruyla ölçülür; gerçek uçuş ADS-B izi üzerinden modellenir.
              </p>
            </div>
          )}

          {!validationLoading && !validation && !validationError && (
            <p className="text-[9px] text-gray-500 leading-snug">OpenSky karşılaştırması hazırlanıyor…</p>
          )}
        </div>
      </section>

      {/* ═══════════════ 2. 4B RL (ML) vs STATİK 2B FİZİK (A*) ═══════════════ */}
      <section className="glass-card rounded-xl p-4 fade-in-up border-violet-500/20" data-testid="ml-physics-panel">
        <PanelHeader
          title="ML (4B RL) vs STATİK FİZİK"
          subtitle="Eşit koşullar: aynı 7 şeritli koridor, aynı 3B GFS rüzgârı (IDW), aynı hava sahası ve aynı OpenAP 4B değerlendirici; iki algoritma tamamen bağımsızdır."
          tone="violet"
          icon={<Cpu size={13} />}
          right={
            <span className={'text-[7px] px-1.5 py-0.5 rounded border ' + (
              routeSel?.reverted
                ? 'border-amber-500/30 text-amber-300 bg-amber-500/10'
                : rlAvailable
                  ? 'border-violet-500/30 text-violet-300 bg-violet-500/10'
                  : 'border-amber-500/30 text-amber-300 bg-amber-500/10'
            )}>
              {routeSel?.reverted ? 'STANDART (FALLBACK)' : rlAvailable ? '4B RL AKTİF' : 'FİZİK'}
            </span>
          }
        />

        <div className="grid grid-cols-2 gap-1.5">
          <Kpi
            label="SÜRE KAZANCI (2B A*'A GÖRE)"
            value={vsStaticTimeSaved != null ? (vsStaticTimeSaved >= 0 ? '−' : '+') + fmt(Math.abs(vsStaticTimeSaved), 1) + ' dk' : '—'}
            sub={vsStaticTimePct != null && staticPhys
              ? (vsStaticTimePct >= 0 ? '%' + fmt(vsStaticTimePct, 1) + ' daha hızlı' : '%' + fmt(Math.abs(vsStaticTimePct), 1) + ' uzun') + ' · ' + fmt(opt.estimated_time_min, 1) + ' vs ' + fmt(staticPhys.estimated_time_min, 1) + ' dk'
              : 'baseline yok'}
            tone={vsStaticTimeSaved != null && vsStaticTimeSaved >= 0 ? 'emerald' : 'amber'}
            icon={<Timer size={9} />}
          />
          <Kpi
            label="MALİYET KAZANCI (2B A*'A GÖRE)"
            value={vsStaticCostSaved != null ? (vsStaticCostSaved >= 0 ? '−$' : '+$') + fmt(Math.abs(vsStaticCostSaved)) : '—'}
            sub={vsStaticCostPct != null && vsStaticFuelSaved != null
              ? (vsStaticCostPct >= 0 ? '%' + fmt(vsStaticCostPct, 1) + ' daha düşük' : '%' + fmt(Math.abs(vsStaticCostPct), 1) + ' fazla') + ' · ' + (vsStaticFuelSaved >= 0 ? '−' : '+') + fmt(Math.abs(vsStaticFuelSaved)) + ' kg yakıt'
              : 'baseline yok'}
            tone={vsStaticCostSaved != null && vsStaticCostSaved >= 0 ? 'emerald' : 'amber'}
            icon={<Wallet size={9} />}
          />
          <Kpi
            label="STEP-CLIMB & İRTİFA"
            value={rlAvailable ? (rl?.step_changes ?? 0) + ' geçiş' : '—'}
            sub={rl?.levels_used?.length ? rl.levels_used.join(' → ') : 'sabit irtifa'}
            tone="emerald"
            icon={<Route size={9} />}
          />
          <Kpi
            label="DİNAMİK HIZ (CI)"
            value={rl?.cost_indices_used?.length ? 'CI ' + rl.cost_indices_used.join('/') : 'CI ' + (opt.cost_index ?? 30)}
            sub={rl?.inference_ms != null ? 'çıkarım ' + fmt(rl.inference_ms, 1) + ' ms · güven %' + fmt((rl.avg_confidence ?? 0) * 100, 0) : 'sabit CI'}
            tone="violet"
            icon={<Gauge size={9} />}
          />
        </div>

        <div className="mt-2 rounded-lg border border-gray-800 bg-black/25 p-2">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[9px] font-bold text-white">4B RL TASARRUFU · STANDART → OPTİMİZE</span>
            <span className="text-[7px] text-gray-500">{result.aircraft_type}</span>
          </div>
          <SavingsGrid
            fuel={rlSavings.fuel} fuelPct={rlSavings.fuelPct}
            time={rlSavings.time} timePct={rlSavings.timePct}
            co2={rlSavings.co2} co2Pct={rlSavings.co2Pct}
            cost={rlSavings.cost} costPct={rlSavings.costPct}
          />
        </div>

        {staticPhys && (
          <div className="mt-2 rounded-lg border border-gray-800 bg-black/25 p-2">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[9px] font-bold text-white">4B RL vs STATİK 2B A* · MUTLAK</span>
              <span className="text-[7px] text-gray-500">aynı 3B rüzgâr</span>
            </div>
            <TableHead left="2B A*" right="4B RL" />
            <Row label="YAKIT" unit="kg" a={staticPhys.estimated_fuel_kg} b={opt.estimated_fuel_kg}
              delta={pct(staticPhys.estimated_fuel_kg, opt.estimated_fuel_kg)} />
            <Row label="SÜRE" unit="dk" digits={1} a={staticPhys.estimated_time_min} b={opt.estimated_time_min}
              delta={pct(staticPhys.estimated_time_min, opt.estimated_time_min)} />
            <Row label="CO₂" unit="kg" a={staticPhys.co2_emission_kg} b={opt.co2_emission_kg}
              delta={pct(staticPhys.co2_emission_kg, opt.co2_emission_kg)} />
            <Row label="SKOR" unit="USD" prefix="$" a={staticCost} b={rlCost}
              delta={pct(staticCost, rlCost)} />
            <p className="mt-1 text-[8px] text-gray-600 leading-snug">
              Her iki algoritma aynı 7 şeritli koridorda ve aynı ağırlıklı USD amaç fonksiyonunda bağımsız yarışır. Statik 2B A* sabit irtifa + sabit CI kullanır; 4B RL step-climb ve dinamik CI uygular.
            </p>
          </div>
        )}

        {staticPhys && (
          <div className="mt-2 rounded-lg border border-gray-800 bg-black/25 p-2">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[9px] font-bold text-white">TASARRUF · 2B A* vs 4B RL</span>
              <span className="text-[7px] text-gray-500">standart → optimize</span>
            </div>
            <TableHead left="2B A*" right="4B RL" />
            <Row label="YAKIT" unit="kg" a={staticSavings.fuel} b={rlSavings.fuel}
              delta={staticSavings.fuel > 0 ? pct(staticSavings.fuel, rlSavings.fuel) : null} />
            <Row label="SÜRE" unit="dk" digits={1} a={staticSavings.time} b={rlSavings.time}
              delta={staticSavings.time > 0 ? pct(staticSavings.time, rlSavings.time) : null} />
            <Row label="CO₂" unit="kg" a={staticSavings.co2} b={rlSavings.co2}
              delta={staticSavings.co2 > 0 ? pct(staticSavings.co2, rlSavings.co2) : null} />
            <Row label="MALİYET" unit="USD" prefix="$" a={staticSavings.cost} b={rlSavings.cost}
              delta={staticSavings.cost > 0 ? pct(staticSavings.cost, rlSavings.cost) : null} />
          </div>
        )}

        {valMetrics && (
          <div className="mt-2 grid grid-cols-3 gap-1 text-[8px]">
            <div className="rounded border border-gray-800 bg-black/30 px-1.5 py-1">
              <span className="text-gray-500">2B'ye Karşı</span>
              <div className="text-emerald-300 font-bold tabular-nums">
                %{fmt(valMetrics.win_rate_vs_best_2d_pct, 1)}
              </div>
              <span className="text-[7px] text-gray-600">kazanma ({valMetrics.val_episodes} rota)</span>
            </div>
            <div className="rounded border border-gray-800 bg-black/30 px-1.5 py-1">
              <span className="text-gray-500">Ort. Kazanç</span>
              <div className="text-violet-300 font-bold tabular-nums">
                %{fmt(valMetrics.mean_cost_savings_vs_best_2d_pct, 2)}
              </div>
              <span className="text-[7px] text-gray-600">en iyi 2B'ye göre</span>
            </div>
            <div className="rounded border border-gray-800 bg-black/30 px-1.5 py-1">
              <span className="text-gray-500">Çıkarım</span>
              <div className="text-cyan-300 font-bold tabular-nums">
                {fmt(valMetrics.avg_inference_ms, 1)} ms
              </div>
              <span className="text-[7px] text-gray-600">uçuş başına</span>
            </div>
          </div>
        )}

        {routeSel && (
          <p className={'mt-1.5 text-[8px] leading-snug ' + (routeSel.reverted ? 'text-amber-400/90' : 'text-gray-500')}>
            <Route size={8} className="inline mr-1 text-violet-400" />
            {routeSel.note}
          </p>
        )}
      </section>

      <details className="px-1">
        <summary className="text-[9px] text-gray-600 cursor-pointer hover:text-violet-400 list-none">
          Varsayımlar ve yöntem notu ▾
        </summary>
        <ul className="mt-1 space-y-0.5 text-[8px] text-gray-600 leading-snug list-disc pl-3">
          <li>4B RL ajanımız (BC Warm-Start + Action-Masked PPO) doğru havacılık birimlerindeki (kt, ft, kg) OpenAP fizik motorunda eğitilmiştir.</li>
          <li>Eşit koşullar gereği Standart, Statik 2B Fizik ve 4B RL aynı 7 şeritli koridorda, aynı IDW 3B rüzgâr alanında ve aynı OpenAP 4B değerlendiricisinde bağımsız yarışır.</li>
          <li>Tüm rotalar (Standart, Statik 2B A*, 4B RL ve gerçek ADS-B izi) aynı ağırlıklı USD skoru ve OpenAP fizik çekirdeğiyle ölçülür.</li>
        </ul>
      </details>
    </div>
  );
}
