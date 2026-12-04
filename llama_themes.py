"""OpenCode TUI colour palettes (extracted from sst/opencode theme assets).

Each entry: {mode: {primary, secondary, accent, error, warning, success, info,
foreground, background, surface, panel, border, border_active, border_subtle,
muted, diff_added, diff_removed}}
"""

THEMES = {
    'aura': {
        'dark': {'primary': '#a277ff', 'secondary': '#f694ff', 'accent': '#a277ff', 'error': '#ff6767', 'warning': '#ffca85', 'success': '#61ffca', 'info': '#a277ff', 'foreground': '#edecee', 'background': '#0f0f0f', 'surface': '#15141b', 'panel': '#15141b', 'border': '#2d2d2d', 'border_active': '#6d6d6d', 'border_subtle': '#2d2d2d', 'muted': '#6d6d6d', 'diff_added': '#61ffca', 'diff_removed': '#ff6767'},
        'light': {'primary': '#a277ff', 'secondary': '#f694ff', 'accent': '#a277ff', 'error': '#ff6767', 'warning': '#ffca85', 'success': '#61ffca', 'info': '#a277ff', 'foreground': '#edecee', 'background': '#0f0f0f', 'surface': '#15141b', 'panel': '#15141b', 'border': '#2d2d2d', 'border_active': '#6d6d6d', 'border_subtle': '#2d2d2d', 'muted': '#6d6d6d', 'diff_added': '#61ffca', 'diff_removed': '#ff6767'},
    },
    'ayu': {
        'dark': {'primary': '#59C2FF', 'secondary': '#D2A6FF', 'accent': '#E6B450', 'error': '#D95757', 'warning': '#E6B673', 'success': '#7FD962', 'info': '#39BAE6', 'foreground': '#BFBDB6', 'background': '#0B0E14', 'surface': '#0F131A', 'panel': '#0D1017', 'border': '#6C7380', 'border_active': '#6C7380', 'border_subtle': '#11151C', 'muted': '#565B66', 'diff_added': '#7FD962', 'diff_removed': '#F26D78'},
        'light': {'primary': '#59C2FF', 'secondary': '#D2A6FF', 'accent': '#E6B450', 'error': '#D95757', 'warning': '#E6B673', 'success': '#7FD962', 'info': '#39BAE6', 'foreground': '#BFBDB6', 'background': '#0B0E14', 'surface': '#0F131A', 'panel': '#0D1017', 'border': '#6C7380', 'border_active': '#6C7380', 'border_subtle': '#11151C', 'muted': '#565B66', 'diff_added': '#7FD962', 'diff_removed': '#F26D78'},
    },
    'carbonfox': {
        'dark': {'primary': '#33b1ff', 'secondary': '#78a9ff', 'accent': '#ff7eb6', 'error': '#ee5396', 'warning': '#f1c21b', 'success': '#25be6a', 'info': '#78a9ff', 'foreground': '#f2f4f8', 'background': '#161616', 'surface': '#1a1a1a', 'panel': '#1e1e1e', 'border': '#303030', 'border_active': '#33b1ff', 'border_subtle': '#262626', 'muted': '#7d848f', 'diff_added': '#50fa7b', 'diff_removed': '#ff6b6b'},
        'light': {'primary': '#0043ce', 'secondary': '#0043ce', 'accent': '#9f1853', 'error': '#9f1853', 'warning': '#007d79', 'success': '#198038', 'info': '#0043ce', 'foreground': '#161616', 'background': '#ffffff', 'surface': '#f4f4f4', 'panel': '#f4f4f4', 'border': '#dcdcdc', 'border_active': '#0043ce', 'border_subtle': '#e8e8e8', 'muted': '#6f6f6f', 'diff_added': '#198038', 'diff_removed': '#9f1853'},
    },
    'catppuccin': {
        'dark': {'primary': '#89b4fa', 'secondary': '#cba6f7', 'accent': '#f5c2e7', 'error': '#f38ba8', 'warning': '#f9e2af', 'success': '#a6e3a1', 'info': '#94e2d5', 'foreground': '#cdd6f4', 'background': '#1e1e2e', 'surface': '#181825', 'panel': '#11111b', 'border': '#313244', 'border_active': '#45475a', 'border_subtle': '#585b70', 'muted': '#9399b2', 'diff_added': '#a6e3a1', 'diff_removed': '#f38ba8'},
        'light': {'primary': '#1e66f5', 'secondary': '#8839ef', 'accent': '#ea76cb', 'error': '#d20f39', 'warning': '#df8e1d', 'success': '#40a02b', 'info': '#179299', 'foreground': '#4c4f69', 'background': '#eff1f5', 'surface': '#e6e9ef', 'panel': '#dce0e8', 'border': '#ccd0da', 'border_active': '#bcc0cc', 'border_subtle': '#acb0be', 'muted': '#7c7f93', 'diff_added': '#40a02b', 'diff_removed': '#d20f39'},
    },
    'catppuccin-frappe': {
        'dark': {'primary': '#8da4e2', 'secondary': '#ca9ee6', 'accent': '#f4b8e4', 'error': '#e78284', 'warning': '#e5c890', 'success': '#a6d189', 'info': '#81c8be', 'foreground': '#c6d0f5', 'background': '#303446', 'surface': '#292c3c', 'panel': '#232634', 'border': '#414559', 'border_active': '#51576d', 'border_subtle': '#626880', 'muted': '#949cb8', 'diff_added': '#a6d189', 'diff_removed': '#e78284'},
        'light': {'primary': '#8da4e2', 'secondary': '#ca9ee6', 'accent': '#f4b8e4', 'error': '#e78284', 'warning': '#e5c890', 'success': '#a6d189', 'info': '#81c8be', 'foreground': '#c6d0f5', 'background': '#303446', 'surface': '#292c3c', 'panel': '#232634', 'border': '#414559', 'border_active': '#51576d', 'border_subtle': '#626880', 'muted': '#949cb8', 'diff_added': '#a6d189', 'diff_removed': '#e78284'},
    },
    'catppuccin-macchiato': {
        'dark': {'primary': '#8aadf4', 'secondary': '#c6a0f6', 'accent': '#f5bde6', 'error': '#ed8796', 'warning': '#eed49f', 'success': '#a6da95', 'info': '#8bd5ca', 'foreground': '#cad3f5', 'background': '#24273a', 'surface': '#1e2030', 'panel': '#181926', 'border': '#363a4f', 'border_active': '#494d64', 'border_subtle': '#5b6078', 'muted': '#939ab7', 'diff_added': '#a6da95', 'diff_removed': '#ed8796'},
        'light': {'primary': '#8aadf4', 'secondary': '#c6a0f6', 'accent': '#f5bde6', 'error': '#ed8796', 'warning': '#eed49f', 'success': '#a6da95', 'info': '#8bd5ca', 'foreground': '#cad3f5', 'background': '#24273a', 'surface': '#1e2030', 'panel': '#181926', 'border': '#363a4f', 'border_active': '#494d64', 'border_subtle': '#5b6078', 'muted': '#939ab7', 'diff_added': '#a6da95', 'diff_removed': '#ed8796'},
    },
    'cobalt2': {
        'dark': {'primary': '#0088ff', 'secondary': '#9a5feb', 'accent': '#2affdf', 'error': '#ff0088', 'warning': '#ffc600', 'success': '#9eff80', 'info': '#ff9d00', 'foreground': '#ffffff', 'background': '#193549', 'surface': '#122738', 'panel': '#1f4662', 'border': '#1f4662', 'border_active': '#0088ff', 'border_subtle': '#0e1e2e', 'muted': '#adb7c9', 'diff_added': '#9eff80', 'diff_removed': '#ff0088'},
        'light': {'primary': '#0066cc', 'secondary': '#7c4dff', 'accent': '#00acc1', 'error': '#e91e63', 'warning': '#ff9800', 'success': '#4caf50', 'info': '#ff5722', 'foreground': '#193549', 'background': '#ffffff', 'surface': '#f5f7fa', 'panel': '#e8ecf1', 'border': '#d3dae3', 'border_active': '#0066cc', 'border_subtle': '#e8ecf1', 'muted': '#5c6b7d', 'diff_added': '#4caf50', 'diff_removed': '#e91e63'},
    },
    'cursor': {
        'dark': {'primary': '#88c0d0', 'secondary': '#81a1c1', 'accent': '#88c0d0', 'error': '#e34671', 'warning': '#f1b467', 'success': '#3fa266', 'info': '#81a1c1', 'foreground': '#e4e4e4', 'background': '#181818', 'surface': '#141414', 'panel': '#262626', 'border': '#e4e4e413', 'border_active': '#88c0d0', 'border_subtle': '#0f0f0f', 'muted': '#e4e4e45e', 'diff_added': '#3fa266', 'diff_removed': '#e34671'},
        'light': {'primary': '#6f9ba6', 'secondary': '#3c7cab', 'accent': '#6f9ba6', 'error': '#cf2d56', 'warning': '#db704b', 'success': '#1f8a65', 'info': '#3c7cab', 'foreground': '#141414', 'background': '#fcfcfc', 'surface': '#f3f3f3', 'panel': '#ededed', 'border': '#14141413', 'border_active': '#6f9ba6', 'border_subtle': '#e0e0e0', 'muted': '#141414ad', 'diff_added': '#1f8a65', 'diff_removed': '#cf2d56'},
    },
    'dracula': {
        'dark': {'primary': '#bd93f9', 'secondary': '#ff79c6', 'accent': '#8be9fd', 'error': '#ff5555', 'warning': '#f1fa8c', 'success': '#50fa7b', 'info': '#ffb86c', 'foreground': '#f8f8f2', 'background': '#282a36', 'surface': '#21222c', 'panel': '#44475a', 'border': '#44475a', 'border_active': '#bd93f9', 'border_subtle': '#191a21', 'muted': '#6272a4', 'diff_added': '#50fa7b', 'diff_removed': '#ff5555'},
        'light': {'primary': '#bd93f9', 'secondary': '#ff79c6', 'accent': '#8be9fd', 'error': '#ff5555', 'warning': '#f1fa8c', 'success': '#50fa7b', 'info': '#ffb86c', 'foreground': '#282a36', 'background': '#f8f8f2', 'surface': '#e8e8e2', 'panel': '#d8d8d2', 'border': '#c8c8c2', 'border_active': '#bd93f9', 'border_subtle': '#e0e0e0', 'muted': '#6272a4', 'diff_added': '#50fa7b', 'diff_removed': '#ff5555'},
    },
    'everforest': {
        'dark': {'primary': '#a7c080', 'secondary': '#7fbbb3', 'accent': '#d699b6', 'error': '#e67e80', 'warning': '#e69875', 'success': '#a7c080', 'info': '#83c092', 'foreground': '#d3c6aa', 'background': '#2d353b', 'surface': '#333c43', 'panel': '#343f44', 'border': '#859289', 'border_active': '#9da9a0', 'border_subtle': '#7a8478', 'muted': '#7a8478', 'diff_added': '#4fd6be', 'diff_removed': '#c53b53'},
        'light': {'primary': '#8da101', 'secondary': '#3a94c5', 'accent': '#df69ba', 'error': '#f85552', 'warning': '#f57d26', 'success': '#8da101', 'info': '#35a77c', 'foreground': '#5c6a72', 'background': '#fdf6e3', 'surface': '#efebd4', 'panel': '#f4f0d9', 'border': '#939f91', 'border_active': '#829181', 'border_subtle': '#a6b0a0', 'muted': '#a6b0a0', 'diff_added': '#1e725c', 'diff_removed': '#c53b53'},
    },
    'flexoki': {
        'dark': {'primary': '#DA702C', 'secondary': '#4385BE', 'accent': '#8B7EC8', 'error': '#D14D41', 'warning': '#DA702C', 'success': '#879A39', 'info': '#3AA99F', 'foreground': '#CECDC3', 'background': '#100F0F', 'surface': '#1C1B1A', 'panel': '#282726', 'border': '#575653', 'border_active': '#6F6E69', 'border_subtle': '#403E3C', 'muted': '#6F6E69', 'diff_added': '#879A39', 'diff_removed': '#D14D41'},
        'light': {'primary': '#205EA6', 'secondary': '#5E409D', 'accent': '#BC5215', 'error': '#AF3029', 'warning': '#BC5215', 'success': '#66800B', 'info': '#24837B', 'foreground': '#100F0F', 'background': '#FFFCF0', 'surface': '#F2F0E5', 'panel': '#E6E4D9', 'border': '#B7B5AC', 'border_active': '#878580', 'border_subtle': '#CECDC3', 'muted': '#6F6E69', 'diff_added': '#66800B', 'diff_removed': '#AF3029'},
    },
    'github': {
        'dark': {'primary': '#58a6ff', 'secondary': '#bc8cff', 'accent': '#39c5cf', 'error': '#f85149', 'warning': '#e3b341', 'success': '#3fb950', 'info': '#d29922', 'foreground': '#c9d1d9', 'background': '#0d1117', 'surface': '#010409', 'panel': '#161b22', 'border': '#30363d', 'border_active': '#58a6ff', 'border_subtle': '#21262d', 'muted': '#8b949e', 'diff_added': '#3fb950', 'diff_removed': '#f85149'},
        'light': {'primary': '#0969da', 'secondary': '#8250df', 'accent': '#1b7c83', 'error': '#cf222e', 'warning': '#9a6700', 'success': '#1a7f37', 'info': '#bc4c00', 'foreground': '#24292f', 'background': '#ffffff', 'surface': '#f6f8fa', 'panel': '#f0f3f6', 'border': '#d0d7de', 'border_active': '#0969da', 'border_subtle': '#d8dee4', 'muted': '#57606a', 'diff_added': '#1a7f37', 'diff_removed': '#cf222e'},
    },
    'gruvbox': {
        'dark': {'primary': '#83a598', 'secondary': '#d3869b', 'accent': '#8ec07c', 'error': '#fb4934', 'warning': '#fe8019', 'success': '#b8bb26', 'info': '#fabd2f', 'foreground': '#ebdbb2', 'background': '#282828', 'surface': '#3c3836', 'panel': '#504945', 'border': '#665c54', 'border_active': '#ebdbb2', 'border_subtle': '#504945', 'muted': '#928374', 'diff_added': '#98971a', 'diff_removed': '#cc241d'},
        'light': {'primary': '#076678', 'secondary': '#8f3f71', 'accent': '#427b58', 'error': '#9d0006', 'warning': '#af3a03', 'success': '#79740e', 'info': '#b57614', 'foreground': '#3c3836', 'background': '#fbf1c7', 'surface': '#ebdbb2', 'panel': '#d5c4a1', 'border': '#bdae93', 'border_active': '#3c3836', 'border_subtle': '#d5c4a1', 'muted': '#7c6f64', 'diff_added': '#79740e', 'diff_removed': '#9d0006'},
    },
    'kanagawa': {
        'dark': {'primary': '#7E9CD8', 'secondary': '#957FB8', 'accent': '#D27E99', 'error': '#E82424', 'warning': '#D7A657', 'success': '#98BB6C', 'info': '#76946A', 'foreground': '#DCD7BA', 'background': '#1F1F28', 'surface': '#2A2A37', 'panel': '#363646', 'border': '#54546D', 'border_active': '#C38D9D', 'border_subtle': '#363646', 'muted': '#727169', 'diff_added': '#98BB6C', 'diff_removed': '#E82424'},
        'light': {'primary': '#2D4F67', 'secondary': '#957FB8', 'accent': '#D27E99', 'error': '#E82424', 'warning': '#D7A657', 'success': '#98BB6C', 'info': '#76946A', 'foreground': '#54433A', 'background': '#F2E9DE', 'surface': '#EAE4D7', 'panel': '#E3DCD2', 'border': '#D4CBBF', 'border_active': '#C38D9D', 'border_subtle': '#DCD4C9', 'muted': '#9E9389', 'diff_added': '#98BB6C', 'diff_removed': '#E82424'},
    },
    'lucent-orng': {
        'dark': {'primary': '#EC5B2B', 'secondary': '#EE7948', 'accent': '#FFF7F1', 'error': '#e06c75', 'warning': '#EC5B2B', 'success': '#6ba1e6', 'info': '#56b6c2', 'foreground': '#eeeeee', 'background': 'transparent', 'surface': 'transparent', 'panel': 'transparent', 'border': '#EC5B2B', 'border_active': '#EE7948', 'border_subtle': '#3c3c3c', 'muted': '#808080', 'diff_added': '#6ba1e6', 'diff_removed': '#c53b53'},
        'light': {'primary': '#EC5B2B', 'secondary': '#EE7948', 'accent': '#c94d24', 'error': '#d1383d', 'warning': '#EC5B2B', 'success': '#0062d1', 'info': '#318795', 'foreground': '#1a1a1a', 'background': 'transparent', 'surface': 'transparent', 'panel': 'transparent', 'border': '#EC5B2B', 'border_active': '#c94d24', 'border_subtle': '#d4d4d4', 'muted': '#8a8a8a', 'diff_added': '#0062d1', 'diff_removed': '#c53b53'},
    },
    'material': {
        'dark': {'primary': '#82aaff', 'secondary': '#c792ea', 'accent': '#89ddff', 'error': '#f07178', 'warning': '#ffcb6b', 'success': '#c3e88d', 'info': '#ffcb6b', 'foreground': '#eeffff', 'background': '#263238', 'surface': '#1e272c', 'panel': '#37474f', 'border': '#37474f', 'border_active': '#82aaff', 'border_subtle': '#1e272c', 'muted': '#546e7a', 'diff_added': '#c3e88d', 'diff_removed': '#f07178'},
        'light': {'primary': '#6182b8', 'secondary': '#7c4dff', 'accent': '#39adb5', 'error': '#e53935', 'warning': '#ffb300', 'success': '#91b859', 'info': '#f4511e', 'foreground': '#263238', 'background': '#fafafa', 'surface': '#f5f5f5', 'panel': '#e7e7e8', 'border': '#e0e0e0', 'border_active': '#6182b8', 'border_subtle': '#eeeeee', 'muted': '#90a4ae', 'diff_added': '#91b859', 'diff_removed': '#e53935'},
    },
    'matrix': {
        'dark': {'primary': '#2eff6a', 'secondary': '#00efff', 'accent': '#c770ff', 'error': '#ff4b4b', 'warning': '#e6ff57', 'success': '#62ff94', 'info': '#30b3ff', 'foreground': '#62ff94', 'background': '#0a0e0a', 'surface': '#0e130d', 'panel': '#141c12', 'border': '#1e2a1b', 'border_active': '#2eff6a', 'border_subtle': '#141c12', 'muted': '#8ca391', 'diff_added': '#1cc24b', 'diff_removed': '#ff4b4b'},
        'light': {'primary': '#1cc24b', 'secondary': '#24f6d9', 'accent': '#c770ff', 'error': '#ff4b4b', 'warning': '#e6ff57', 'success': '#1cc24b', 'info': '#30b3ff', 'foreground': '#203022', 'background': '#eef3ea', 'surface': '#e4ebe1', 'panel': '#dae1d7', 'border': '#748476', 'border_active': '#1cc24b', 'border_subtle': '#dae1d7', 'muted': '#748476', 'diff_added': '#1cc24b', 'diff_removed': '#ff4b4b'},
    },
    'mercury': {
        'dark': {'primary': '#8da4f5', 'secondary': '#a7b6f8', 'accent': '#8da4f5', 'error': '#fc92b4', 'warning': '#fc9b6f', 'success': '#77c599', 'info': '#77becf', 'foreground': '#dddde5', 'background': '#171721', 'surface': '#10101a', 'panel': '#272735', 'border': '#b4b7c81f', 'border_active': '#8da4f5', 'border_subtle': '#b4b7c814', 'muted': '#9d9da8', 'diff_added': '#77c599', 'diff_removed': '#fc92b4'},
        'light': {'primary': '#5266eb', 'secondary': '#465bd1', 'accent': '#8da4f5', 'error': '#b0175f', 'warning': '#a44200', 'success': '#036e43', 'info': '#007f95', 'foreground': '#363644', 'background': '#ffffff', 'surface': '#fbfcfd', 'panel': '#f4f5f9', 'border': '#7073931a', 'border_active': '#5266eb', 'border_subtle': '#7073930f', 'muted': '#70707d', 'diff_added': '#036e43', 'diff_removed': '#b0175f'},
    },
    'monokai': {
        'dark': {'primary': '#66d9ef', 'secondary': '#ae81ff', 'accent': '#a6e22e', 'error': '#f92672', 'warning': '#e6db74', 'success': '#a6e22e', 'info': '#fd971f', 'foreground': '#f8f8f2', 'background': '#272822', 'surface': '#1e1f1c', 'panel': '#3e3d32', 'border': '#3e3d32', 'border_active': '#66d9ef', 'border_subtle': '#1e1f1c', 'muted': '#75715e', 'diff_added': '#a6e22e', 'diff_removed': '#f92672'},
        'light': {'primary': '#66d9ef', 'secondary': '#ae81ff', 'accent': '#a6e22e', 'error': '#f92672', 'warning': '#fd971f', 'success': '#a6e22e', 'info': '#fd971f', 'foreground': '#272822', 'background': '#fafafa', 'surface': '#f0f0f0', 'panel': '#e0e0e0', 'border': '#d0d0d0', 'border_active': '#66d9ef', 'border_subtle': '#e8e8e8', 'muted': '#75715e', 'diff_added': '#a6e22e', 'diff_removed': '#f92672'},
    },
    'nightowl': {
        'dark': {'primary': '#82AAFF', 'secondary': '#7fdbca', 'accent': '#c792ea', 'error': '#EF5350', 'warning': '#ecc48d', 'success': '#c5e478', 'info': '#82AAFF', 'foreground': '#d6deeb', 'background': '#011627', 'surface': '#0b253a', 'panel': '#0b253a', 'border': '#5f7e97', 'border_active': '#82AAFF', 'border_subtle': '#5f7e97', 'muted': '#5f7e97', 'diff_added': '#c5e478', 'diff_removed': '#EF5350'},
        'light': {'primary': '#82AAFF', 'secondary': '#7fdbca', 'accent': '#c792ea', 'error': '#EF5350', 'warning': '#ecc48d', 'success': '#c5e478', 'info': '#82AAFF', 'foreground': '#d6deeb', 'background': '#011627', 'surface': '#0b253a', 'panel': '#0b253a', 'border': '#5f7e97', 'border_active': '#82AAFF', 'border_subtle': '#5f7e97', 'muted': '#5f7e97', 'diff_added': '#c5e478', 'diff_removed': '#EF5350'},
    },
    'nord': {
        'dark': {'primary': '#88C0D0', 'secondary': '#81A1C1', 'accent': '#8FBCBB', 'error': '#BF616A', 'warning': '#D08770', 'success': '#A3BE8C', 'info': '#88C0D0', 'foreground': '#ECEFF4', 'background': '#2E3440', 'surface': '#3B4252', 'panel': '#434C5E', 'border': '#434C5E', 'border_active': '#4C566A', 'border_subtle': '#434C5E', 'muted': '#8B95A7', 'diff_added': '#A3BE8C', 'diff_removed': '#BF616A'},
        'light': {'primary': '#5E81AC', 'secondary': '#81A1C1', 'accent': '#8FBCBB', 'error': '#BF616A', 'warning': '#D08770', 'success': '#A3BE8C', 'info': '#5E81AC', 'foreground': '#2E3440', 'background': '#ECEFF4', 'surface': '#E5E9F0', 'panel': '#D8DEE9', 'border': '#4C566A', 'border_active': '#434C5E', 'border_subtle': '#4C566A', 'muted': '#3B4252', 'diff_added': '#A3BE8C', 'diff_removed': '#BF616A'},
    },
    'one-dark': {
        'dark': {'primary': '#61afef', 'secondary': '#c678dd', 'accent': '#56b6c2', 'error': '#e06c75', 'warning': '#e5c07b', 'success': '#98c379', 'info': '#d19a66', 'foreground': '#abb2bf', 'background': '#282c34', 'surface': '#21252b', 'panel': '#353b45', 'border': '#393f4a', 'border_active': '#61afef', 'border_subtle': '#2c313a', 'muted': '#5c6370', 'diff_added': '#98c379', 'diff_removed': '#e06c75'},
        'light': {'primary': '#4078f2', 'secondary': '#a626a4', 'accent': '#0184bc', 'error': '#e45649', 'warning': '#c18401', 'success': '#50a14f', 'info': '#986801', 'foreground': '#383a42', 'background': '#fafafa', 'surface': '#f0f0f1', 'panel': '#eaeaeb', 'border': '#d1d1d2', 'border_active': '#4078f2', 'border_subtle': '#e0e0e1', 'muted': '#a0a1a7', 'diff_added': '#50a14f', 'diff_removed': '#e45649'},
    },
    'opencode': {
        'dark': {'primary': '#fab283', 'secondary': '#5c9cf5', 'accent': '#9d7cd8', 'error': '#e06c75', 'warning': '#f5a742', 'success': '#7fd88f', 'info': '#56b6c2', 'foreground': '#eeeeee', 'background': '#0a0a0a', 'surface': '#141414', 'panel': '#1e1e1e', 'border': '#484848', 'border_active': '#606060', 'border_subtle': '#3c3c3c', 'muted': '#808080', 'diff_added': '#4fd6be', 'diff_removed': '#c53b53'},
        'light': {'primary': '#3b7dd8', 'secondary': '#7b5bb6', 'accent': '#d68c27', 'error': '#d1383d', 'warning': '#d68c27', 'success': '#3d9a57', 'info': '#318795', 'foreground': '#1a1a1a', 'background': '#ffffff', 'surface': '#fafafa', 'panel': '#f5f5f5', 'border': '#b8b8b8', 'border_active': '#a0a0a0', 'border_subtle': '#d4d4d4', 'muted': '#8a8a8a', 'diff_added': '#1e725c', 'diff_removed': '#c53b53'},
    },
    'orng': {
        'dark': {'primary': '#EC5B2B', 'secondary': '#EE7948', 'accent': '#FFF7F1', 'error': '#e06c75', 'warning': '#EC5B2B', 'success': '#6ba1e6', 'info': '#56b6c2', 'foreground': '#eeeeee', 'background': '#0a0a0a', 'surface': '#141414', 'panel': '#1e1e1e', 'border': '#EC5B2B', 'border_active': '#EE7948', 'border_subtle': '#3c3c3c', 'muted': '#808080', 'diff_added': '#6ba1e6', 'diff_removed': '#c53b53'},
        'light': {'primary': '#EC5B2B', 'secondary': '#EE7948', 'accent': '#c94d24', 'error': '#d1383d', 'warning': '#EC5B2B', 'success': '#0062d1', 'info': '#318795', 'foreground': '#1a1a1a', 'background': '#ffffff', 'surface': '#FFF7F1', 'panel': '#f5f0eb', 'border': '#EC5B2B', 'border_active': '#c94d24', 'border_subtle': '#d4d4d4', 'muted': '#8a8a8a', 'diff_added': '#0062d1', 'diff_removed': '#c53b53'},
    },
    'osaka-jade': {
        'dark': {'primary': '#2DD5B7', 'secondary': '#D2689C', 'accent': '#549e6a', 'error': '#FF5345', 'warning': '#E5C736', 'success': '#549e6a', 'info': '#2DD5B7', 'foreground': '#C1C497', 'background': '#111c18', 'surface': '#1a2520', 'panel': '#23372B', 'border': '#3d4a44', 'border_active': '#2DD5B7', 'border_subtle': '#23372B', 'muted': '#53685B', 'diff_added': '#549e6a', 'diff_removed': '#FF5345'},
        'light': {'primary': '#1faa90', 'secondary': '#a8527a', 'accent': '#3d7a52', 'error': '#c7392d', 'warning': '#b5a020', 'success': '#3d7a52', 'info': '#1faa90', 'foreground': '#111c18', 'background': '#F6F5DD', 'surface': '#E8E7CC', 'panel': '#D5D4B8', 'border': '#A8A78C', 'border_active': '#1faa90', 'border_subtle': '#D5D4B8', 'muted': '#53685B', 'diff_added': '#3d7a52', 'diff_removed': '#c7392d'},
    },
    'palenight': {
        'dark': {'primary': '#82aaff', 'secondary': '#c792ea', 'accent': '#89ddff', 'error': '#f07178', 'warning': '#ffcb6b', 'success': '#c3e88d', 'info': '#f78c6c', 'foreground': '#a6accd', 'background': '#292d3e', 'surface': '#1e2132', 'panel': '#32364a', 'border': '#32364a', 'border_active': '#82aaff', 'border_subtle': '#1e2132', 'muted': '#676e95', 'diff_added': '#c3e88d', 'diff_removed': '#f07178'},
        'light': {'primary': '#4976eb', 'secondary': '#a854f2', 'accent': '#00acc1', 'error': '#e53935', 'warning': '#ffb300', 'success': '#91b859', 'info': '#f4511e', 'foreground': '#292d3e', 'background': '#fafafa', 'surface': '#f5f5f5', 'panel': '#e7e7e8', 'border': '#e0e0e0', 'border_active': '#4976eb', 'border_subtle': '#eeeeee', 'muted': '#8796b0', 'diff_added': '#91b859', 'diff_removed': '#e53935'},
    },
    'rosepine': {
        'dark': {'primary': '#9ccfd8', 'secondary': '#c4a7e7', 'accent': '#ebbcba', 'error': '#eb6f92', 'warning': '#f6c177', 'success': '#31748f', 'info': '#9ccfd8', 'foreground': '#e0def4', 'background': '#191724', 'surface': '#1f1d2e', 'panel': '#26233a', 'border': '#403d52', 'border_active': '#9ccfd8', 'border_subtle': '#21202e', 'muted': '#6e6a86', 'diff_added': '#31748f', 'diff_removed': '#eb6f92'},
        'light': {'primary': '#31748f', 'secondary': '#907aa9', 'accent': '#d7827e', 'error': '#b4637a', 'warning': '#ea9d34', 'success': '#286983', 'info': '#56949f', 'foreground': '#575279', 'background': '#faf4ed', 'surface': '#fffaf3', 'panel': '#f2e9e1', 'border': '#dfdad9', 'border_active': '#31748f', 'border_subtle': '#f4ede8', 'muted': '#9893a5', 'diff_added': '#286983', 'diff_removed': '#b4637a'},
    },
    'solarized': {
        'dark': {'primary': '#268bd2', 'secondary': '#6c71c4', 'accent': '#2aa198', 'error': '#dc322f', 'warning': '#b58900', 'success': '#859900', 'info': '#cb4b16', 'foreground': '#839496', 'background': '#002b36', 'surface': '#073642', 'panel': '#073642', 'border': '#073642', 'border_active': '#586e75', 'border_subtle': '#073642', 'muted': '#586e75', 'diff_added': '#859900', 'diff_removed': '#dc322f'},
        'light': {'primary': '#268bd2', 'secondary': '#6c71c4', 'accent': '#2aa198', 'error': '#dc322f', 'warning': '#b58900', 'success': '#859900', 'info': '#cb4b16', 'foreground': '#657b83', 'background': '#fdf6e3', 'surface': '#eee8d5', 'panel': '#eee8d5', 'border': '#eee8d5', 'border_active': '#93a1a1', 'border_subtle': '#eee8d5', 'muted': '#93a1a1', 'diff_added': '#859900', 'diff_removed': '#dc322f'},
    },
    'synthwave84': {
        'dark': {'primary': '#36f9f6', 'secondary': '#ff7edb', 'accent': '#b084eb', 'error': '#fe4450', 'warning': '#fede5d', 'success': '#72f1b8', 'info': '#ff8b39', 'foreground': '#ffffff', 'background': '#262335', 'surface': '#1e1a29', 'panel': '#2a2139', 'border': '#495495', 'border_active': '#36f9f6', 'border_subtle': '#241b2f', 'muted': '#848bbd', 'diff_added': '#72f1b8', 'diff_removed': '#fe4450'},
        'light': {'primary': '#00bcd4', 'secondary': '#e91e63', 'accent': '#9c27b0', 'error': '#f44336', 'warning': '#ff9800', 'success': '#4caf50', 'info': '#ff5722', 'foreground': '#262335', 'background': '#fafafa', 'surface': '#f5f5f5', 'panel': '#eeeeee', 'border': '#e0e0e0', 'border_active': '#00bcd4', 'border_subtle': '#f0f0f0', 'muted': '#5c5c8a', 'diff_added': '#4caf50', 'diff_removed': '#f44336'},
    },
    'tokyonight': {
        'dark': {'primary': '#82aaff', 'secondary': '#c099ff', 'accent': '#ff966c', 'error': '#ff757f', 'warning': '#ff966c', 'success': '#c3e88d', 'info': '#82aaff', 'foreground': '#c8d3f5', 'background': '#1a1b26', 'surface': '#1e2030', 'panel': '#222436', 'border': '#737aa2', 'border_active': '#9099b2', 'border_subtle': '#545c7e', 'muted': '#828bb8', 'diff_added': '#4fd6be', 'diff_removed': '#c53b53'},
        'light': {'primary': '#2e7de9', 'secondary': '#9854f1', 'accent': '#b15c00', 'error': '#f52a65', 'warning': '#b15c00', 'success': '#587539', 'info': '#2e7de9', 'foreground': '#3760bf', 'background': '#e1e2e7', 'surface': '#d5d6db', 'panel': '#c8c9ce', 'border': '#737a8c', 'border_active': '#5a607d', 'border_subtle': '#9699a8', 'muted': '#8990a3', 'diff_added': '#1e725c', 'diff_removed': '#c53b53'},
    },
    'vercel': {
        'dark': {'primary': '#0070F3', 'secondary': '#52A8FF', 'accent': '#8E4EC6', 'error': '#E5484D', 'warning': '#FFB224', 'success': '#46A758', 'info': '#52A8FF', 'foreground': '#EDEDED', 'background': '#000000', 'surface': '#1A1A1A', 'panel': '#292929', 'border': '#1F1F1F', 'border_active': '#454545', 'border_subtle': '#1A1A1A', 'muted': '#878787', 'diff_added': '#63C46D', 'diff_removed': '#FF6166'},
        'light': {'primary': '#0070F3', 'secondary': '#0062D1', 'accent': '#8E4EC6', 'error': '#DC3545', 'warning': '#FF9500', 'success': '#388E3C', 'info': '#0070F3', 'foreground': '#171717', 'background': '#FFFFFF', 'surface': '#FAFAFA', 'panel': '#EAEAEA', 'border': '#EAEAEA', 'border_active': '#999999', 'border_subtle': '#EAEAEA', 'muted': '#666666', 'diff_added': '#46A758', 'diff_removed': '#E5484D'},
    },
    'vesper': {
        'dark': {'primary': '#FFC799', 'secondary': '#99FFE4', 'accent': '#FFC799', 'error': '#FF8080', 'warning': '#FFC799', 'success': '#99FFE4', 'info': '#FFC799', 'foreground': '#FFF', 'background': '#101010', 'surface': '#101010', 'panel': '#101010', 'border': '#282828', 'border_active': '#FFC799', 'border_subtle': '#1C1C1C', 'muted': '#A0A0A0', 'diff_added': '#99FFE4', 'diff_removed': '#FF8080'},
        'light': {'primary': '#FFC799', 'secondary': '#99FFE4', 'accent': '#FFC799', 'error': '#FF8080', 'warning': '#FFC799', 'success': '#99FFE4', 'info': '#FFC799', 'foreground': '#101010', 'background': '#FFF', 'surface': '#F0F0F0', 'panel': '#E0E0E0', 'border': '#D0D0D0', 'border_active': '#FFC799', 'border_subtle': '#E8E8E8', 'muted': '#A0A0A0', 'diff_added': '#99FFE4', 'diff_removed': '#FF8080'},
    },
    'zenburn': {
        'dark': {'primary': '#8cd0d3', 'secondary': '#dc8cc3', 'accent': '#93e0e3', 'error': '#cc9393', 'warning': '#f0dfaf', 'success': '#7f9f7f', 'info': '#dfaf8f', 'foreground': '#dcdccc', 'background': '#3f3f3f', 'surface': '#4f4f4f', 'panel': '#5f5f5f', 'border': '#5f5f5f', 'border_active': '#8cd0d3', 'border_subtle': '#4f4f4f', 'muted': '#9f9f9f', 'diff_added': '#7f9f7f', 'diff_removed': '#cc9393'},
        'light': {'primary': '#5f7f8f', 'secondary': '#8f5f8f', 'accent': '#5f8f8f', 'error': '#8f5f5f', 'warning': '#8f8f5f', 'success': '#5f8f5f', 'info': '#8f7f5f', 'foreground': '#3f3f3f', 'background': '#ffffef', 'surface': '#f5f5e5', 'panel': '#ebebdb', 'border': '#d0d0c0', 'border_active': '#5f7f8f', 'border_subtle': '#e0e0d0', 'muted': '#6f6f6f', 'diff_added': '#5f8f5f', 'diff_removed': '#8f5f5f'},
    },
}

THEME_NAMES = list(THEMES)
