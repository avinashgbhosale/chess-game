import { useCallback, useEffect, useRef, useState } from 'react'
import Alert from '@mui/material/Alert'
import AppBar from '@mui/material/AppBar'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import Chip from '@mui/material/Chip'
import CircularProgress from '@mui/material/CircularProgress'
import Container from '@mui/material/Container'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import IconButton from '@mui/material/IconButton'
import Paper from '@mui/material/Paper'
import Snackbar from '@mui/material/Snackbar'
import Stack from '@mui/material/Stack'
import Toolbar from '@mui/material/Toolbar'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import AddIcon from '@mui/icons-material/Add'
import FlagIcon from '@mui/icons-material/Flag'
import SwapVertIcon from '@mui/icons-material/SwapVert'
import UndoIcon from '@mui/icons-material/Undo'
import * as api from './api.js'
import Board from './Board.jsx'
import SetupDialog from './SetupDialog.jsx'
import { GLYPHS, NAMES, pieceSx } from './pieces.js'

const STORAGE_KEY = 'chess.gameId'
const capital = (text) => text[0].toUpperCase() + text.slice(1)

function statusOf(game) {
  const winner = game.winner && capital(game.winner)
  switch (game.status) {
    case 'checkmate':
      return { severity: 'success', text: `Checkmate. ${winner} wins.` }
    case 'resigned':
      return { severity: 'info', text: `${capital(game.winner === 'white' ? 'black' : 'white')} resigned. ${winner} wins.` }
    case 'stalemate':
      return { severity: 'info', text: 'Draw by stalemate.' }
    case 'insufficient_material':
      return { severity: 'info', text: 'Draw. Neither side has enough pieces to checkmate.' }
    case 'threefold_repetition':
      return { severity: 'info', text: 'Draw. The same position came up three times.' }
    case 'fifty_moves':
      return { severity: 'info', text: 'Draw. Fifty moves passed without a capture or pawn move.' }
    case 'draw':
      return { severity: 'info', text: 'Draw.' }
    default:
      return null
  }
}

function Captured({ symbols, white }) {
  const order = 'qrbnp'
  const sorted = [...symbols].sort((a, b) => order.indexOf(a) - order.indexOf(b))
  return (
    <Box sx={{ minHeight: 28, display: 'flex', flexWrap: 'wrap', alignItems: 'center' }} aria-label="Captured pieces">
      {sorted.map((symbol, index) => (
        <Box key={index} component="span" sx={{ ...pieceSx(white), WebkitTextStroke: white ? '0.8px #1c1c1c' : '0', fontSize: 22, mr: '-2px' }}>
          {GLYPHS[symbol]}
        </Box>
      ))}
    </Box>
  )
}

function PlayerRow({ game, color, name }) {
  const toMove = game.status === 'in_progress' && game.turn === color
  // Pieces this side has captured are the other colour.
  return (
    <Stack direction="row" spacing={1} sx={{ alignItems: 'center', minHeight: 36 }}>
      <Box sx={{ width: 14, height: 14, borderRadius: '50%', bgcolor: color === 'white' ? '#fafafa' : '#1c1c1c', border: '1px solid', borderColor: 'text.secondary' }} />
      <Typography sx={{ fontWeight: toMove ? 700 : 400 }}>{name}</Typography>
      {toMove && <Chip size="small" color="primary" label={game.computers_turn ? 'Thinking…' : 'To move'} />}
      <Box sx={{ flex: 1 }} />
      <Captured symbols={game.captured[color]} white={color !== 'white'} />
    </Stack>
  )
}

export default function App() {
  const [options, setOptions] = useState(null)
  const [game, setGame] = useState(null)
  const [loading, setLoading] = useState(true)
  const [setupOpen, setSetupOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [flipped, setFlipped] = useState(false)
  const [promotion, setPromotion] = useState(null)
  const [confirmResign, setConfirmResign] = useState(false)
  const historyEnd = useRef(null)

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const loaded = await api.getOptions()
        if (cancelled) return
        setOptions(loaded)
        const saved = localStorage.getItem(STORAGE_KEY)
        const existing = saved ? await api.getGame(saved).catch(() => null) : null
        if (cancelled) return
        if (existing) setGame(existing)
        else setSetupOpen(true)
      } catch {
        if (!cancelled) setError('Could not reach the game server. Check that it is running, then reload.')
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [])

  const run = useCallback(async (action) => {
    setBusy(true)
    try {
      setGame(await action())
      return true
    } catch (problem) {
      if (problem.status === 404) {
        localStorage.removeItem(STORAGE_KEY)
        setGame(null)
        setSetupOpen(true)
      }
      setError(problem.message)
      return false
    } finally {
      setBusy(false)
    }
  }, [])

  // Ask the computer for its move whenever the turn passes to it.
  const waitingFor = game?.computers_turn ? `${game.id}:${game.history.length}` : null
  useEffect(() => {
    if (!waitingFor) return
    const id = waitingFor.split(':')[0]
    let cancelled = false
    api
      .computerMove(id)
      .then((next) => !cancelled && setGame(next))
      .catch((problem) => !cancelled && setError(problem.message))
    return () => {
      cancelled = true
    }
  }, [waitingFor])

  useEffect(() => {
    historyEnd.current?.scrollIntoView({ block: 'nearest' })
  }, [game?.history.length])

  const start = async (settings) => {
    setBusy(true)
    try {
      const created = await api.createGame(settings)
      localStorage.setItem(STORAGE_KEY, created.id)
      setGame(created)
      setFlipped(false)
      setSetupOpen(false)
    } catch (problem) {
      setError(problem.message)
    } finally {
      setBusy(false)
    }
  }

  const move = (from, to, needsPromotion) => {
    if (needsPromotion) setPromotion({ from, to })
    else run(() => api.makeMove(game.id, from, to))
  }

  if (loading) {
    return (
      <Box sx={{ height: '100%', display: 'grid', placeItems: 'center' }}>
        <CircularProgress aria-label="Loading" />
      </Box>
    )
  }

  const vsComputer = game?.mode === 'pvc'
  const base = vsComputer ? game.human_color : 'white'
  const orientation = flipped ? (base === 'white' ? 'black' : 'white') : base
  const top = orientation === 'white' ? 'black' : 'white'
  const playerName = (color) => {
    if (!vsComputer) return capital(color)
    if (color === game.human_color) return 'You'
    const level = options.levels.find((item) => item.key === game.level)?.label
    const style = options.styles.find((item) => item.key === game.style)?.label
    return `Computer (${[level, style].filter(Boolean).join(', ')})`
  }
  const status = game && statusOf(game)
  const over = game && game.status !== 'in_progress'
  const pairs = []
  if (game) for (let i = 0; i < game.history.length; i += 2) pairs.push(game.history.slice(i, i + 2))

  return (
    <Box sx={{ minHeight: '100%', display: 'flex', flexDirection: 'column' }}>
      <AppBar position="static" color="primary" enableColorOnDark>
        <Toolbar>
          <Typography variant="h6" component="h1" sx={{ flex: 1 }}>
            ♞ Chess
          </Typography>
          <Button color="inherit" startIcon={<AddIcon />} onClick={() => setSetupOpen(true)} disabled={!options}>
            New game
          </Button>
        </Toolbar>
      </AppBar>

      <Container maxWidth="lg" sx={{ py: { xs: 2, md: 3 }, flex: 1 }}>
        {game && (
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={3} sx={{ alignItems: { xs: 'center', md: 'flex-start' }, justifyContent: 'center' }}>
            <Stack spacing={1} sx={{ width: '100%', maxWidth: 'min(640px, calc(100vh - 190px))', minWidth: 260 }}>
              <PlayerRow game={game} color={top} name={playerName(top)} />
              <Board
                key={game.id}
                game={game}
                orientation={orientation}
                disabled={busy || over || game.computers_turn}
                onMove={move}
              />
              <PlayerRow game={game} color={orientation} name={playerName(orientation)} />
            </Stack>

            <Paper variant="outlined" sx={{ width: '100%', maxWidth: { xs: 640, md: 320 }, p: 2 }}>
              <Stack spacing={2}>
                {status ? (
                  <Alert severity={status.severity} role="status">
                    {status.text}
                  </Alert>
                ) : (
                  <Alert severity={game.in_check ? 'warning' : 'info'} icon={false} role="status">
                    {game.computers_turn
                      ? 'The computer is thinking…'
                      : `${vsComputer ? 'Your' : `${capital(game.turn)}'s`} turn${game.in_check ? '. Check!' : '.'}`}
                  </Alert>
                )}

                <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                  <Button
                    size="small"
                    variant="outlined"
                    startIcon={<UndoIcon />}
                    disabled={busy || game.computers_turn || !game.can_undo}
                    onClick={() => run(() => api.undoMove(game.id))}
                  >
                    Undo
                  </Button>
                  <Button
                    size="small"
                    variant="outlined"
                    color="error"
                    startIcon={<FlagIcon />}
                    disabled={busy || over || game.computers_turn}
                    onClick={() => setConfirmResign(true)}
                  >
                    Resign
                  </Button>
                  <Box sx={{ flex: 1 }} />
                  <Tooltip title="Flip board">
                    <IconButton aria-label="Flip board" onClick={() => setFlipped((value) => !value)}>
                      <SwapVertIcon />
                    </IconButton>
                  </Tooltip>
                </Stack>

                <Box>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                    Moves
                  </Typography>
                  <Box sx={{ maxHeight: { xs: 160, md: 360 }, overflowY: 'auto', fontVariantNumeric: 'tabular-nums' }}>
                    {pairs.length === 0 && <Typography color="text.secondary">No moves yet.</Typography>}
                    {pairs.map(([white, black], index) => (
                      <Box key={index} sx={{ display: 'grid', gridTemplateColumns: '2.5em 1fr 1fr', py: 0.25 }}>
                        <Typography color="text.secondary">{index + 1}.</Typography>
                        <Typography>{white}</Typography>
                        <Typography>{black}</Typography>
                      </Box>
                    ))}
                    <div ref={historyEnd} />
                  </Box>
                </Box>

                {over && (
                  <Button variant="contained" startIcon={<AddIcon />} onClick={() => setSetupOpen(true)}>
                    New game
                  </Button>
                )}
              </Stack>
            </Paper>
          </Stack>
        )}
      </Container>

      {options && (
        <SetupDialog
          open={setupOpen}
          options={options}
          busy={busy}
          canCancel={Boolean(game)}
          onCancel={() => setSetupOpen(false)}
          onStart={start}
        />
      )}

      <Dialog open={Boolean(promotion)} onClose={() => setPromotion(null)}>
        <DialogTitle>Promote pawn to</DialogTitle>
        <DialogContent>
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 64px))', gap: 1 }}>
            {['q', 'r', 'b', 'n'].map((symbol) => (
              <Button
                key={symbol}
                variant="outlined"
                aria-label={capital(NAMES[symbol])}
                onClick={() => {
                  const { from, to } = promotion
                  setPromotion(null)
                  run(() => api.makeMove(game.id, from, to, symbol))
                }}
                sx={{ minWidth: 0, p: 0, aspectRatio: '1', bgcolor: '#b9c99d', '&:hover': { bgcolor: '#a9bd87' } }}
              >
                <Box component="span" sx={{ ...pieceSx(game?.turn === 'white'), fontSize: 'clamp(26px, 9vw, 40px)' }}>
                  {GLYPHS[symbol]}
                </Box>
              </Button>
            ))}
          </Box>
        </DialogContent>
      </Dialog>

      <Dialog open={confirmResign} onClose={() => setConfirmResign(false)}>
        <DialogTitle>Resign this game?</DialogTitle>
        <DialogActions>
          <Button onClick={() => setConfirmResign(false)}>Keep playing</Button>
          <Button
            color="error"
            variant="contained"
            onClick={() => {
              setConfirmResign(false)
              run(() => api.resignGame(game.id))
            }}
          >
            Resign
          </Button>
        </DialogActions>
      </Dialog>

      <Snackbar open={Boolean(error)} autoHideDuration={6000} onClose={() => setError('')} anchorOrigin={{ vertical: 'bottom', horizontal: 'center' }}>
        <Alert severity="error" variant="filled" onClose={() => setError('')}>
          {error}
        </Alert>
      </Snackbar>
    </Box>
  )
}
