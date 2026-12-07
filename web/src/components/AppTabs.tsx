export type AppTab = 'detect' | 'people';

interface AppTabsProps {
  value: AppTab;
  onChange: (tab: AppTab) => void;
}

export function AppTabs({ value, onChange }: AppTabsProps) {
  return (
    <div className="app-tabs" role="tablist" aria-label="Face Studio sections">
      <button
        type="button"
        role="tab"
        id="tab-detect"
        aria-controls="panel-detect"
        aria-selected={value === 'detect'}
        tabIndex={value === 'detect' ? 0 : -1}
        className={`app-tab${value === 'detect' ? ' app-tab--active' : ''}`}
        onClick={() => onChange('detect')}
      >
        Detect &amp; recognise
      </button>
      <button
        type="button"
        role="tab"
        id="tab-people"
        aria-controls="panel-people"
        aria-selected={value === 'people'}
        tabIndex={value === 'people' ? 0 : -1}
        className={`app-tab${value === 'people' ? ' app-tab--active' : ''}`}
        onClick={() => onChange('people')}
      >
        People
      </button>
    </div>
  );
}
