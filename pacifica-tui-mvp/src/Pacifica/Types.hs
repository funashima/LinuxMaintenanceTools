{-# LANGUAGE OverloadedStrings #-}

module Pacifica.Types
  ( PackageName(..)
  , VersionDiff(..)
  , PackageEntry(..)
  , AptCommand(..)
  , Mode(..)
  , CommandStream(..)
  , CommandResult(..)
  , AppEvent(..)
  , Name(..)
  , AppState(..)
  , selectedPackages
  , selectedPackageCount
  , appendLogLine
  , appendLogLines
  , keepLast
  , nonEmptyLines
  , tshow
  ) where

import qualified Brick.BChan as BChan
import qualified Data.Text as T
import qualified Data.Vector as Vec

import Data.Text (Text)
import System.Exit (ExitCode)

newtype PackageName = PackageName { unPackageName :: Text }
  deriving (Eq, Ord, Show)

data VersionDiff
  = Same
  | Revision
  | Patch
  | Minor
  | Major
  deriving (Eq, Show)

data PackageEntry = PackageEntry
  { pkgName      :: PackageName
  , pkgCurrent   :: Text
  , pkgCandidate :: Text
  , pkgArch      :: Text
  , pkgOrigin    :: Text
  , pkgSelected  :: Bool
  , pkgDiff      :: VersionDiff
  }
  deriving (Eq, Show)

data AptCommand
  = AptUpdate
  | AptListUpgradable
  | AptUpgradeSelected [PackageName]
  | AptAutoremoveDryRun
  | AptAutoremove
  deriving (Eq, Show)

data Mode
  = Idle
  | Running AptCommand
  | ConfirmUpgrade [PackageName]
  | ConfirmAutoremove [PackageName]
  | InfoMode Text
  | ErrorMode Text
  deriving (Eq, Show)

data CommandStream
  = Stdout
  | Stderr
  deriving (Eq, Show)

data CommandResult = CommandResult
  { crExitCode :: ExitCode
  , crStdout   :: Text
  , crStderr   :: Text
  }
  deriving (Eq, Show)

data AppEvent
  = CommandOutput AptCommand CommandStream Text
  | CommandFinished AptCommand CommandResult
  deriving (Eq, Show)

data Name
  = PackageViewport
  | LogViewport
  deriving (Eq, Ord, Show)

data AppState = AppState
  { appPackages     :: Vec.Vector PackageEntry
  , appCursor       :: Int
  , appMode         :: Mode
  , appLogs         :: Vec.Vector Text
  , appRefreshAfter :: Bool
  , appChan         :: BChan.BChan AppEvent
  }

selectedPackages :: AppState -> [PackageName]
selectedPackages st =
  [ pkgName e | e <- Vec.toList (appPackages st), pkgSelected e ]

selectedPackageCount :: AppState -> Int
selectedPackageCount =
  length . selectedPackages

appendLogLine :: Text -> AppState -> AppState
appendLogLine line =
  appendLogLines [line]

appendLogLines :: [Text] -> AppState -> AppState
appendLogLines ls st =
  st { appLogs = keepLast 600 (appLogs st <> Vec.fromList ls) }

keepLast :: Int -> Vec.Vector a -> Vec.Vector a
keepLast n v =
  Vec.drop (max 0 (Vec.length v - n)) v

nonEmptyLines :: Text -> [Text]
nonEmptyLines =
  filter (not . T.null) . map T.stripEnd . T.lines

tshow :: Show a => a -> Text
tshow = T.pack . show
