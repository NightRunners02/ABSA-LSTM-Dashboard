import React, { useEffect, useId, useRef, useState } from 'react';
import { Info } from 'lucide-react';
import { HyperparameterTooltipSpec } from '../utils/trainingPresets';

interface HyperparameterTooltipProps {
  spec: HyperparameterTooltipSpec;
  align?: 'left' | 'right' | 'center';
}

export const HyperparameterTooltip: React.FC<HyperparameterTooltipProps> = React.memo(({
  spec,
  align = 'left',
}) => {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLSpanElement | null>(null);
  const closeTimeoutRef = useRef<number | null>(null);
  const tooltipId = useId();

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent | TouchEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('touchstart', handleOutside, { passive: true });
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('touchstart', handleOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [open]);

  useEffect(() => {
    return () => {
      if (closeTimeoutRef.current !== null) {
        window.clearTimeout(closeTimeoutRef.current);
      }
    };
  }, []);

  const openNow = () => {
    if (closeTimeoutRef.current !== null) {
      window.clearTimeout(closeTimeoutRef.current);
      closeTimeoutRef.current = null;
    }
    setOpen(true);
  };

  const scheduleClose = () => {
    if (closeTimeoutRef.current !== null) {
      window.clearTimeout(closeTimeoutRef.current);
    }
    closeTimeoutRef.current = window.setTimeout(() => {
      setOpen(false);
    }, 110);
  };

  const positionClass =
    align === 'right'
      ? 'right-0'
      : align === 'center'
        ? 'left-1/2 -translate-x-1/2'
        : 'left-0';

  return (
    <span
      ref={containerRef}
      className="relative inline-flex items-center align-middle"
      onMouseEnter={openNow}
      onMouseLeave={scheduleClose}
    >
      <button
        type="button"
        aria-label={`Informasi ${spec.title}`}
        aria-expanded={open}
        aria-describedby={open ? tooltipId : undefined}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        onFocus={openNow}
        onBlur={scheduleClose}
        className="inline-flex items-center justify-center w-4 h-4 rounded-full text-slate-400 hover:text-blue-600 dark:text-slate-500 dark:hover:text-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-500 transition-colors"
      >
        <Info className="w-3.5 h-3.5" />
      </button>

      {open && (
        <div
          id={tooltipId}
          role="tooltip"
          className={`absolute bottom-full mb-2 ${positionClass} z-40 w-64 sm:w-72 max-w-[calc(100vw-2rem)] p-3 rounded-lg bg-white dark:bg-[#0B1120] border border-slate-200 dark:border-slate-700 shadow-xl text-left text-[11px] leading-relaxed text-slate-700 dark:text-slate-300`}
        >
          <div className="font-semibold text-slate-900 dark:text-slate-100 mb-1">
            {spec.title}
          </div>
          <p className="text-slate-600 dark:text-slate-300 mb-2">{spec.description}</p>
          <div className="space-y-1 pt-1.5 border-t border-slate-100 dark:border-slate-800">
            <div>
              <span className="font-semibold text-slate-800 dark:text-slate-200">Dampak: </span>
              <span>{spec.impact}</span>
            </div>
            <div>
              <span className="font-semibold text-blue-600 dark:text-blue-400">Rekomendasi: </span>
              <span>{spec.recommendation}</span>
            </div>
          </div>
        </div>
      )}
    </span>
  );
});
