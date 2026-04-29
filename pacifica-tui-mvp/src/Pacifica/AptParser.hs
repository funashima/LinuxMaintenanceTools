{-# LANGUAGE OverloadedStrings #-}

module Pacifica.AptParser
  ( parseAptList
  , parseAptListLine
  , parseAutoremoveCandidates
  ) where

import qualified Data.Set as Set
import qualified Data.Text as T

import Control.Monad (when)
import Data.Char (isDigit)
import Data.List (sort)
import Data.Maybe (mapMaybe)
import Data.Text (Text)

import Pacifica.Types
  ( PackageEntry(..)
  , PackageName(..)
  )
import Pacifica.Version (versionDiffLevel)

parseAptList :: Text -> [PackageEntry]
parseAptList =
  mapMaybe parseAptListLine . T.lines

parseAptListLine :: Text -> Maybe PackageEntry
parseAptListLine line = do
  let ws = T.words (T.strip line)
  when (length ws < 6) Nothing

  let pkgAndOrigin = ws !! 0
      candidate = ws !! 1
      arch = ws !! 2
      tag1 = ws !! 3
      tag2 = ws !! 4
      currentRaw = T.intercalate " " (drop 5 ws)
      current = T.dropWhileEnd (== ']') currentRaw
      (pkgText, slashOrigin) = T.breakOn "/" pkgAndOrigin
      origin = T.drop 1 slashOrigin

  if T.null pkgText
      || T.null origin
      || tag1 /= "[upgradable"
      || tag2 /= "from:"
    then Nothing
    else
      let diff = versionDiffLevel current candidate
      in Just
          PackageEntry
            { pkgName = PackageName pkgText
            , pkgCurrent = current
            , pkgCandidate = candidate
            , pkgArch = arch
            , pkgOrigin = origin
            , pkgSelected = True
            , pkgDiff = diff
            }

parseAutoremoveCandidates :: Text -> [PackageName]
parseAutoremoveCandidates text =
  let names =
        case dropWhile (not . T.isInfixOf "The following packages will be REMOVED:") (T.lines text) of
          [] -> []
          (_:rest) -> collectAutoremove rest
  in
    map PackageName $
      sort $
        Set.toList $
          Set.fromList names

collectAutoremove :: [Text] -> [Text]
collectAutoremove [] = []
collectAutoremove (line:rest)
  | T.null (T.strip line) = []
  | isAptSummaryLine line = []
  | otherwise = T.words (T.strip line) <> collectAutoremove rest

isAptSummaryLine :: Text -> Bool
isAptSummaryLine line =
  case T.words (T.strip line) of
    (n:word:_) -> T.all isDigit n && "upgraded" `T.isPrefixOf` word
    _ -> False
