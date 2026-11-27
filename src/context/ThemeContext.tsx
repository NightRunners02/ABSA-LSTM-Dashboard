import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';

export type ThemeMode = 'dark' | 'light';

const THEME_STORAGE_KEY = 'absa-dashboard-theme';

interface ThemeContextValue {
  theme: ThemeMode;
  isDark: boolean;
  toggleTheme: () => void;
  setTheme: (mode: ThemeMode) => void;
}

const ThemeContext = createContext<ThemeContextValue>({
  theme: 'dark',
  isDark: true,
  toggleTheme: () => {},
  setTheme: () => {},
});

function getInitialTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'dark';
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === 'light' || stored === 'dark') return stored;
  } catch {
    // ignore storage access issues
  }
  return 'dark';
}

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setThemeState] = useState<ThemeMode>(getInitialTheme);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const setTheme = useCallback((mode: ThemeMode) => {
    setThemeState(mode);
  }, []);

  const value = useMemo(
    () => ({
      theme,
      isDark: theme === 'dark',
      toggleTheme,
      setTheme,
    }),
    [theme, toggleTheme, setTheme]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
};

export function useTheme(): ThemeContextValue {
  return useContext(ThemeContext);
}

export function getChartTheme(isDark: boolean) {
  return {
    gridStroke: isDark ? '#1E293B' : '#E2E8F0',
    axisStroke: isDark ? '#334155' : '#CBD5E1',
    tickFill: isDark ? '#94A3B8' : '#475569',
    pieStroke: isDark ? '#0F172A' : '#94A3B8',
    tooltipStyle: {
      backgroundColor: isDark ? '#0B1120' : '#FFFFFF',
      borderColor: isDark ? '#334155' : '#CBD5E1',
      borderRadius: '8px',
      fontSize: '12px',
      color: isDark ? '#F1F5F9' : '#0F172A',
    },
    legendStyle: {
      fontSize: '12px',
      color: isDark ? '#CBD5E1' : '#334155',
    },
    emptyCellBg: isDark ? '#0B1120' : '#F1F5F9',
  };
}
