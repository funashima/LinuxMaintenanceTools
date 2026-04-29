{-# LANGUAGE OverloadedStrings #-}

module Pacifica.Process
  ( runCommandAndSend
  ) where

import qualified Brick.BChan as BChan
import qualified Data.Text as T

import Control.Concurrent (forkIO, newEmptyMVar, putMVar, takeMVar)
import Control.Exception (SomeException, try)
import Control.Monad (void)
import Data.Maybe (fromMaybe)
import Data.Text (Text)
import System.Exit (ExitCode(..))
import System.IO
  ( BufferMode(..)
  , Handle
  , hGetLine
  , hIsEOF
  , hSetBuffering
  , hSetEncoding
  , utf8
  )
import System.Process
  ( CreateProcess(..)
  , StdStream(..)
  , createProcess
  , proc
  , waitForProcess
  )

import Pacifica.AptCommand (toProcess)
import Pacifica.Types
  ( AppEvent(..)
  , AptCommand
  , CommandResult(..)
  , CommandStream(..)
  )

runCommandAndSend :: BChan.BChan AppEvent -> AptCommand -> IO ()
runCommandAndSend chan cmd = do
  result <- try (runStreamingProcess chan cmd) :: IO (Either SomeException CommandResult)
  case result of
    Left e ->
      BChan.writeBChan chan $
        CommandFinished cmd $
          CommandResult
            { crExitCode = ExitFailure 127
            , crStdout = ""
            , crStderr = T.pack (show e)
            }
    Right r ->
      BChan.writeBChan chan (CommandFinished cmd r)

runStreamingProcess :: BChan.BChan AppEvent -> AptCommand -> IO CommandResult
runStreamingProcess chan cmd = do
  let (exe, args) = toProcess cmd
  (_, stdoutHandle, stderrHandle, ph) <-
    createProcess
      (proc exe args)
        { std_in = NoStream
        , std_out = CreatePipe
        , std_err = CreatePipe
        }

  let outH = fromMaybe (error "stdout pipe was not created") stdoutHandle
      errH = fromMaybe (error "stderr pipe was not created") stderrHandle

  prepareHandle outH
  prepareHandle errH

  outVar <- newEmptyMVar
  errVar <- newEmptyMVar

  void $ forkIO $ readStreamSafe chan cmd Stdout outH >>= putMVar outVar
  void $ forkIO $ readStreamSafe chan cmd Stderr errH >>= putMVar errVar

  exitCode <- waitForProcess ph
  outLines <- takeMVar outVar
  errLines <- takeMVar errVar

  pure
    CommandResult
      { crExitCode = exitCode
      , crStdout = T.unlines outLines
      , crStderr = T.unlines errLines
      }

prepareHandle :: Handle -> IO ()
prepareHandle h = do
  hSetEncoding h utf8
  hSetBuffering h LineBuffering

readStream :: BChan.BChan AppEvent -> AptCommand -> CommandStream -> Handle -> IO [Text]
readStream chan cmd stream h =
  go []
  where
    go acc = do
      eof <- hIsEOF h
      if eof
        then pure (reverse acc)
        else do
          line <- T.pack <$> hGetLine h
          BChan.writeBChan chan (CommandOutput cmd stream line)
          go (line : acc)


readStreamSafe :: BChan.BChan AppEvent -> AptCommand -> CommandStream -> Handle -> IO [Text]
readStreamSafe chan cmd stream h = do
  result <- try (readStream chan cmd stream h) :: IO (Either SomeException [Text])
  case result of
    Right xs -> pure xs
    Left e -> do
      BChan.writeBChan chan $
        CommandOutput cmd stream ("[stream exception] " <> T.pack (show e))
      pure []
